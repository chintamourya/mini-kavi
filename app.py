from functools import lru_cache
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from kavi import Kavi, load
app=FastAPI(title='Wisdom Engine')
@lru_cache(maxsize=1)
def engine(): return Kavi(load(),'azure')
class Question(BaseModel):
    question: str=Field(min_length=1,max_length=2000)
    graph: bool=True
@app.post('/ask')
def ask(body:Question):
    try: return engine().ask(body.question,body.graph)
    except Exception as exc: raise HTTPException(503,'Retrieval or generation unavailable; inspect server configuration') from exc
