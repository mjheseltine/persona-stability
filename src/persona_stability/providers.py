"""Provider adapters. SDKs are optional and imported only when used."""
from __future__ import annotations
import json
import os
from urllib.request import Request, urlopen
from dataclasses import dataclass

@dataclass
class Completion:
    text: str
    usage: dict | None = None
    actual_model: str | None = None
    finish_reason: str | None = None

class Provider:
    name="custom"
    def __init__(self, model, **settings):
        if not isinstance(model,str) or not model.strip(): raise ValueError("Model must be a nonempty string")
        forbidden={"model","messages","system","stream","api_key","authorization","headers","extra_headers","extra_body"}
        if forbidden.intersection(settings): raise ValueError("Reserved or secret provider settings; use environment variables for API keys")
        self.model=model; self.settings=settings
    def specification(self):
        return {"provider":self.name,"model":self.model,"settings":self.settings}
    def complete(self,system,user):
        raise NotImplementedError

class OllamaProvider(Provider):
    name="ollama"
    def __init__(self,model,base_url="http://localhost:11434",timeout=180,**settings):
        super().__init__(model,**settings); self.base_url=base_url.rstrip("/"); self.timeout=timeout
    def specification(self):
        return {**super().specification(),"base_url":self.base_url}
    def body(self,system,user):
        return {"model":self.model,"messages":[{"role":"system","content":system},{"role":"user","content":user}],"stream":False,**self.settings}
    def complete(self,system,user):
        req=Request(self.base_url+"/api/chat",data=json.dumps(self.body(system,user)).encode(),headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=self.timeout) as f:
            obj=json.load(f)
        return Completion(obj["message"]["content"],{k:obj.get(k) for k in ("prompt_eval_count","eval_count")},obj.get("model"),obj.get("done_reason"))

class OpenAIProvider(Provider):
    name="openai"
    def body(self,system,user):
        return {"model":self.model,"messages":[{"role":"system","content":system},{"role":"user","content":user}],**self.settings}
    def complete(self,system,user):
        from openai import OpenAI
        if not hasattr(self,"_client"):
            self._client=OpenAI(max_retries=0)
        r=self._client.chat.completions.create(**self.body(system,user)); c=r.choices[0]
        return Completion(c.message.content or "",r.usage.model_dump() if r.usage else {},r.model,c.finish_reason)
    def batch_request(self,request_id,system,user):
        return {"custom_id":request_id,"method":"POST","url":"/v1/chat/completions","body":self.body(system,user)}
    def decode_batch(self,row):
        response=row.get("response") or {}; body=response.get("body") or {}
        if row.get("error") or response.get("status_code")!=200 or not body.get("choices"):
            raise ValueError(str(row.get("error") or body.get("error") or response.get("status_code")))
        c=body["choices"][0]
        return Completion(c["message"].get("content") or "",body.get("usage"),body.get("model"),c.get("finish_reason"))

class AnthropicProvider(Provider):
    name="anthropic"
    def body(self,system,user):
        return {"model":self.model,"system":system,"messages":[{"role":"user","content":user}],"max_tokens":128,**self.settings}
    def complete(self,system,user):
        from anthropic import Anthropic
        if not hasattr(self,"_client"):
            self._client=Anthropic(max_retries=0)
        r=self._client.messages.create(**self.body(system,user))
        return Completion("".join(b.text for b in r.content if b.type=="text"),r.usage.model_dump(),r.model,r.stop_reason)
    def batch_request(self,request_id,system,user):
        return {"custom_id":request_id,"params":self.body(system,user)}
    def decode_batch(self,row):
        result=row["result"]
        if result["type"]!="succeeded":
            raise ValueError(str(result))
        m=result["message"]
        return Completion("".join(b["text"] for b in m["content"] if b["type"]=="text"),m.get("usage"),m.get("model"),m.get("stop_reason"))

class CallableProvider(Provider):
    name="custom"
    def __init__(self,model,function,**settings):
        super().__init__(model,**settings); self.function=function
    def complete(self,system,user):
        r=self.function(system,user)
        return r if isinstance(r,Completion) else Completion(r)


def get_provider(provider,model,settings):
    if isinstance(provider,Provider):
        if model is not None or settings:
            raise ValueError("Configure model/settings on the provider instance itself")
        return provider
    cls={"ollama":OllamaProvider,"openai":OpenAIProvider,"anthropic":AnthropicProvider}.get(provider)
    if cls is None or not model:
        raise ValueError("Specify a provider and model, or pass a Provider instance")
    return cls(model,**settings)
