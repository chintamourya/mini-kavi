"""Cloud clients. Credentials are read only from environment / local .env."""
import os, json, hashlib, time
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
load_dotenv(Path(__file__).with_name('.env'))

BOOK_METADATA={
    'Bhagavad Gita': {'book_key':'gita','translator':'Edwin Arnold','gutenberg_id':2388,'location_type':'editorial passage'},
    'Meditations': {'book_key':'meditations','translator':'George Long','gutenberg_id':6920,'location_type':'section'},
    'Dhammapada': {'book_key':'dhammapada','translator':'F. Max Müller','gutenberg_id':2017,'location_type':'verse'},
}

def passage_metadata(p):
    source=BOOK_METADATA[p.book]
    return {
        'chunk_id':p.id,
        'book':p.book,
        'book_key':source['book_key'],
        'translator':source['translator'],
        'gutenberg_id':source['gutenberg_id'],
        'chapter':p.chapter,
        'section':p.section,
        'location_type':source['location_type'],
    }

def client():
    from openai import OpenAI
    return OpenAI(base_url=os.environ['AZURE_OPENAI_BASE_URL'],api_key=os.environ['AZURE_OPENAI_API_KEY'],timeout=120,max_retries=2)

def generate(prompt, payload):
    response=client().responses.create(model=os.getenv('AZURE_OPENAI_CHAT_DEPLOYMENT','gpt-5-mini'),instructions=prompt,input=json.dumps(payload,ensure_ascii=False),reasoning={'effort':'low'},text={'format':{'type':'json_object'}},max_output_tokens=3500)
    if response.status!='completed': raise RuntimeError(f'Generation status: {response.status}')
    return json.loads(response.output_text)

class Cloud:
    def __init__(self):
        from pinecone import Pinecone, ServerlessSpec
        self.client=client(); self.pc=Pinecone(api_key=os.environ['PINECONE_API_KEY']); self.name=os.getenv('PINECONE_INDEX_NAME','wisdom-retrieval-v1'); self.dim=int(os.getenv('EMBEDDING_DIMENSIONS','1536')); self.model=os.getenv('AZURE_OPENAI_EMBEDDING_DEPLOYMENT','text-embedding-3-small')
        if self.name not in self.pc.list_indexes().names():
            self.pc.create_index(name=self.name,dimension=self.dim,metric='cosine',spec=ServerlessSpec(cloud=os.getenv('PINECONE_CLOUD','aws'),region=os.getenv('PINECONE_REGION','us-east-1')))
        for _ in range(90):
            desc=self.pc.describe_index(self.name)
            if desc.status.ready: break
            time.sleep(2)
        else: raise RuntimeError('Pinecone index did not become ready')
        if desc.dimension!=self.dim or desc.metric!='cosine': raise ValueError('Index dimensions or metric mismatch')
        self.index=self.pc.Index(host=desc.host)
    def embed(self,texts):
        r=self.client.embeddings.create(model=self.model,input=texts,dimensions=self.dim)
        return [v.embedding for v in sorted(r.data,key=lambda v:v.index)]
    def prepare(self,passages):
        fingerprint=hashlib.sha256(json.dumps([(p.id,p.text) for p in passages],ensure_ascii=False).encode()+self.model.encode()+str(self.dim).encode()).hexdigest()[:16]
        self.namespace=os.getenv('PINECONE_NAMESPACE','passages-v1')+'-'+fingerprint
        stats=self.index.describe_index_stats(); ns=stats.namespaces.get(self.namespace)
        if ns and ns.vector_count==len(passages): return
        for i in range(0,len(passages),64):
            batch=passages[i:i+64]; vectors=self.embed([p.text for p in batch]); self.index.upsert(namespace=self.namespace,vectors=[{'id':p.id,'values':v,'metadata':passage_metadata(p)} for p,v in zip(batch,vectors)])
        for _ in range(60):
            ns=self.index.describe_index_stats().namespaces.get(self.namespace)
            if ns and ns.vector_count==len(passages): return
            time.sleep(2)
        raise RuntimeError('Pinecone indexing not yet consistent')
    def scores(self,q,passages):
        # Retrieve all small-corpus IDs so graph candidates can be ranked by the same semantic signal.
        vector=self.embed([q])[0]; r=self.index.query(namespace=self.namespace,vector=vector,top_k=len(passages),include_metadata=False,include_values=False)
        lookup={m.id:m.score for m in r.matches}
        return np.array([lookup.get(p.id,-1.0) for p in passages])
