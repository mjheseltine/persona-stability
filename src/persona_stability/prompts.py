"""Customizable prompt rendering and strict categorical output validation."""
import json
from dataclasses import dataclass
from .design import code

DEFAULT_SYSTEM = ("Answer the survey question from the perspective of the supplied persona, if any. "
                  "Select exactly one permitted response code. Return only a JSON object with the key response_code. "
                  "Do not include an explanation.")
DEFAULT_TEMPLATE = "Respondent profile:\n{persona}\n\nSurvey question:\n{question}\n\nResponse options:\n{options}\n\nReturn only JSON with the key response_code."

@dataclass(frozen=True)
class PromptTemplate:
    system: str = DEFAULT_SYSTEM
    user: str = DEFAULT_TEMPLATE
    attribute_template: str = "{name}: {value}"
    empty_persona: str = "(No respondent profile provided)"

    def render(self, persona, condition, question):
        profile="\n".join(self.attribute_template.format(name=a,value=persona[a]) for a in condition.attributes)
        options="\n".join(f"{k}: {v}" for k,v in question.options.items())
        return self.system,self.user.format(persona=profile or self.empty_persona,question=question.text,options=options)


def parse_response(raw, options):
    """No extraction from prose, no silent coercion to a permitted category."""
    try:
        obj=json.loads(raw)
    except (TypeError,ValueError):
        return None,"malformed_json"
    if not isinstance(obj,dict) or set(obj)!={"response_code"}:
        return None,"invalid_schema"
    c=code(obj["response_code"])
    if c not in options:
        return c,"invalid_code"
    return c,None
