"""SQLite checkpoint storage. One writer per run directory."""
import sqlite3
import json
from contextlib import contextmanager
from pathlib import Path


def dumps(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))

class Storage:
    def __init__(self,directory):
        self.directory=Path(directory); self.directory.mkdir(parents=True,exist_ok=True)
        self.path=self.directory/'run.sqlite3'
        with self.connect() as db:
            db.executescript('''CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, persona_id TEXT, question_id TEXT, condition TEXT, system TEXT, user TEXT, human_response TEXT, UNIQUE(persona_id,question_id,condition));
            CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY REFERENCES requests(id), raw TEXT, response_code TEXT, valid_output INTEGER NOT NULL, api_error INTEGER NOT NULL, error TEXT, usage TEXT, actual_model TEXT, finish_reason TEXT);
            CREATE TABLE IF NOT EXISTS attempts (attempt INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT, result TEXT NOT NULL);''')
    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path); db.row_factory=sqlite3.Row; db.execute('PRAGMA foreign_keys=ON')
        try:
            with db: yield db
        finally: db.close()
    def initialize(self,manifest,requests):
        m=dumps(manifest)
        with self.connect() as db:
            old=db.execute("SELECT value FROM meta WHERE key='manifest'").fetchone()
            if old:
                if old[0]!=m: raise ValueError('Run directory belongs to a different design or model. Choose a new directory.')
                return
            db.executemany('INSERT INTO requests VALUES (?,?,?,?,?,?,?)',requests)
            db.execute('INSERT INTO meta VALUES (?,?)',('manifest',m))
        (self.directory/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    def pending(self,retry_errors=False,limit=None):
        sql='SELECT q.* FROM requests q LEFT JOIN results r ON q.id=r.id WHERE r.id IS NULL'
        if retry_errors: sql+=' OR r.api_error=1'
        sql+=' ORDER BY q.rowid'
        if limit is not None: sql+=' LIMIT '+str(limit)
        with self.connect() as db:
            yield from (dict(r) for r in db.execute(sql))
    def record(self,rid,result):
        with self.connect() as db:
            old=db.execute('SELECT api_error FROM results WHERE id=?',(rid,)).fetchone()
            if old and not old[0]: return False
            db.execute('INSERT INTO attempts(id,result) VALUES (?,?)',(rid,dumps(result)))
            db.execute('INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?)',(rid,result['raw'],result['response_code'],int(result['valid_output']),int(result['api_error']),result['error'],dumps(result['usage']),result['actual_model'],result['finish_reason']))
            return True
    def request(self,rid):
        with self.connect() as db:
            row=db.execute('SELECT * FROM requests WHERE id=?',(rid,)).fetchone()
            if row is None: raise ValueError(f'Unknown request ID: {rid}')
            return dict(row)
    def status(self):
        with self.connect() as db:
            n=db.execute('SELECT count(*) FROM requests').fetchone()[0]
            r=db.execute('SELECT count(*),coalesce(sum(valid_output),0),coalesce(sum(api_error),0) FROM results').fetchone()
        return {'expected':n,'recorded':r[0],'valid':r[1],'api_errors':r[2],'missing':n-r[0]}
    def predictions(self,model):
        with self.connect() as db:
            for row in db.execute('SELECT q.id AS request_id,q.persona_id,q.question_id,q.condition,q.human_response,r.* FROM requests q JOIN results r ON q.id=r.id ORDER BY q.rowid'):
                r=dict(row); r.pop('id'); r['valid_output']=bool(r['valid_output']); r['api_error']=bool(r['api_error']); r['usage']=json.loads(r['usage']); r['model']=model
                yield r
