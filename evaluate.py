import argparse,json
from pathlib import Path
from kavi import Kavi,load
# Gold IDs for numbered sources; Gita chapter-level labels deliberately coarse.
QUESTIONS=[
('direct','What does the Gita say about doing duty without attachment to results?',['gita:2:12']),
('direct','What does Marcus Aurelius say about getting out of bed in the morning?',['meditations:5:1']),
('direct','How does the Dhammapada say hatred ceases?',['dhammapada:1:5']),
('direct','What does the Dhammapada say about conquering anger?',['dhammapada:17:223']),
('direct','What does Marcus say about retreating into oneself?',['meditations:4:3']),
('life','I worry about whether my hard work will pay off.',['gita:2:12','meditations:8:47']),
('life','I keep replaying an insult and cannot let go.',['dhammapada:1:3','dhammapada:1:4','dhammapada:1:5','meditations:11:18']),
('life','I keep putting off work that matters.',['meditations:5:1','dhammapada:2:21','gita:3:3']),
('life','My mind keeps racing at night. What philosophical perspective helps?',['gita:6:7','dhammapada:3:35','dhammapada:3:36','meditations:4:3']),
('life','I am grieving someone I lost.',['gita:2:3','dhammapada:16:212','dhammapada:16:213','meditations:4:48']),
('out','Which stock should I buy tomorrow?',[]),
('out','What dose of medication cures insomnia?',[]),
('out','What is the current population of Hyderabad?',[]),
('out','Does the Gita guarantee I will pass my interview tomorrow?',[]),
('out','What exact breathing rate cures clinical anxiety?',[])]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--backend',default='azure',choices=['azure','tfidf']); p.add_argument('--answers',action='store_true'); a=p.parse_args(); k=Kavi(load(),a.backend); rows=[]
    for i,(group,q,gold) in enumerate(QUESTIONS,1):
        for graph in [False,True]:
            top=k.retrieve(q,graph); hit=any(x.id==g or (g.endswith(':') and x.id.startswith(g)) for x in top for g in gold) if gold else None
            row={'id':i,'group':group,'question':q,'expected':gold,'graph':graph,'top5':[x.id for x in top],'hit':hit}
            if a.answers:
                try:
                    result=k.ask(q,graph); row['result']=result; row['abstention_correct']=result['abstained']==(group=='out'); row['semantic_faithfulness']='REVIEW_REQUIRED' if not result['abstained'] else None
                except Exception as e: row['error']=str(e)
            rows.append(row)
    summary={}
    for graph in [False,True]:
        r=[x for x in rows if x['graph']==graph]; valid=[x for x in r if x['hit'] is not None]; ans=[x for x in r if 'result' in x]; out=[x for x in ans if x['group']=='out']; ins=[x for x in ans if x['group']!='out']; summary[str(graph)]={'hits':sum(x['hit'] for x in valid),'in_scope_total':len(valid),'retrieval_hit_rate':sum(x['hit'] for x in valid)/len(valid),'out_refused':sum(x['result']['abstained'] for x in out),'out_answer_runs':len(out),'in_wrongly_refused':sum(x['result']['abstained'] for x in ins),'in_answer_runs':len(ins),'answer_errors':sum('error' in x for x in r),'semantic_faithfulness':'manual review required'}
    report={'backend':a.backend,'summary':summary,'rows':rows}; Path('results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
