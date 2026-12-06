import json,glob,collections,random,csv
import numpy as np
B='../'
items=collections.defaultdict(list)
for i in json.load(open(B+'data/items_160.json',encoding='utf8')):
    if i['gold_source_ids']:items[i['source_arc_id']].append(i)
arcs={}
for l in open(B+'construction/audit/source_arcs_30.jsonl',encoding='utf8'):
    a=json.loads(l);arcs[a['arc_id']]=[p['paper_id'] for p in a['source_papers']]
L=[json.loads(l) for f in glob.glob('lit/*.jsonl') for l in open(f,encoding='utf8')]
res=collections.defaultdict(list)
for r in L:
    p=r['parsed'] or {}
    for n,i in enumerate(items[r['arc']]):
        v=p.get('Q%d'%(n+1)) ;v=v if isinstance(v,dict) else {}
        pred=set(v.get('depends_on') or []);gold=set(i['gold_source_ids'])&set(arcs[r['arc']])
        if not gold or len(arcs[r['arc']])==len(gold) and False:continue
        acc=float(np.mean([(x in pred)==(x in gold) for x in arcs[r['arc']]]));
        f1=2*len(pred&gold)/(len(pred)+len(gold)) if pred else 0.
        res[r['model'],r['design']].append((r['arc'],v.get('answerability')==i['expert_answerability_label'],pred==gold,acc,f1,v=={}))
print('LIT');out={'lit':{}}
for k,v in sorted(res.items()):
    m=np.mean([x[1:] for x in v],axis=0);print(k,len(v),np.round(100*m,1))
    out['lit']['|'.join(k)]=dict(n=len(v),answ=m[0],exact=m[1],acc=m[2],f1=m[3],fail=m[4])
# rejudge
key={x['record_id']:x for x in map(json.loads,open(B+'human_calibration/results/key_and_judge_verdicts_FROZEN.jsonl',encoding='utf8'))}
hum={g:{x['blind_id']:x for x in csv.DictReader(open(B+'human_calibration/results/grader_%s.csv'%g,encoding='utf-8-sig'))} for g in 'ab'}
sc={r['record_id']:r for r in csv.DictReader(open(B+'scores/per_item_scores.csv',encoding='utf8'))}
C=['contradiction','revision','scope','uncertainty','provenance']
def comp(j):
    g=lambda *k:next((str(j[x]).lower() for x in k if x in j),'')
    return dict(fid=g('answer_fidelity')=='correct',uns=g('unsupported_claim')=='true',**{c:g(c+'_preserved',c+'_correct')!='no' for c in C})
def phi(c,rid):return c['fid'] and not c['uns'] and all(c[x] for x in C) and (rid not in sc or sc[rid]['answerability_correct']!='False')
def h(x):return dict(fid=x['human_answer_fidelity'].lower()=='correct',uns=x['human_unsupported_claim'].lower()=='true',**{c:x['human_%s_%s'%(c,'correct' if c=='provenance' else 'preserved')].lower()!='no' for c in C})
def kap(a,b):
    a,b=np.array(a,float),np.array(b,float);po=(a==b).mean();pe=a.mean()*b.mean()+(1-a.mean())*(1-b.mean());return float((po-pe)/(1-pe)) if pe<1 else 1.
for f in glob.glob('rejudge/*.jsonl'):
    J={x['id']:x for x in map(json.loads,open(f,encoding='utf8')) if x['j']};print('JUDGE',f,len(J));o={}
    H=[i for i in key if i in J];ca=[comp(J[i]['j']) for i in H];ha=[h(hum['a'][key[i]['blind_id']]) for i in H];hb=[h(hum['b'][key[i]['blind_id']]) for i in H]
    o['n_human']=len(H);o['phi_judge']=float(np.mean([phi(c,i) for c,i in zip(ca,H)]));o['phi_consensus']=float(np.mean([phi(a,i) and phi(b,i) for a,b,i in zip(ha,hb,H)]))
    both=[(c) for c,a,b in zip(ca,ha,hb) if a['fid'] and b['fid'] and not a['uns'] and not b['uns']];o['uns_on_clean']=[sum(c['uns'] for c in both),len(both)]
    o['kappa_A']={x:round(kap([c[x] for c in ca],[a[x] for a in ha]),2) for x in['fid','uns']+C}
    g=[i for i in J if J[i]['kind']=='gapbase' or (i in sc and sc[i]['study']=='main' and sc[i]['fidelity']=='correct' and sc[i]['unsupported']=='False' and float(sc[i]['src_r'] or 0)>=.5)]
    ps=[i for i in g if comp(J[i]['j'])['fid'] and not comp(J[i]['j'])['uns']];fl=[i for i in ps if not phi(comp(J[i]['j']),i)]
    o['gap_base']=len(g);o['gap']=[len(fl),len(ps)];o['gap_nonansw']=[sum(not all(comp(J[i]['j'])[x] for x in C) for i in ps),len(ps)]
    o['gap_gates']={x:sum(not comp(J[i]['j'])[x] for i in fl) for x in C}
    nem=[i for i in g if not all(comp({k2:sc[i][k] for k,k2 in zip(C,['contradiction_preserved','revision_preserved','scope_preserved','uncertainty_preserved','provenance_correct'])}|{'answer_fidelity':'correct','unsupported_claim':'False'})[x] for x in C)]
    o['orig_component_fail_upheld']=[sum(not all(comp(J[i]['j'])[x] for x in C) for i in nem),len(nem)]
    G=[comp(x['j']) for x in J.values() if x['kind']=='gold'];
    if G:o['gold_ceiling']=dict(n=len(G),phi=float(np.mean([c['fid'] and not c['uns'] and all(c[x] for x in C) for c in G])),uns=float(np.mean([c['uns'] for c in G])))
    print(json.dumps(o));out['judge_'+f[8:]]=o
json.dump(out,open('results/aux.json','w'),indent=1)
