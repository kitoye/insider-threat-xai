"""CERT r4.2 / r5.2 / r6.2 -> one row per user and active day.
Usage: extract.py ROOT ANSWERS VERSION OUT      e.g. extract.py /data/r5.2 /ans/answers 5.2 day.pkl
Same features as the r4.2 run. Columns that only some releases have are used when present:
email 'activity' (r5+: only Send rows are counted, as r4.2 holds sent mail only), file 'to/from_removable_media'
and 'activity', http 'activity' (r6: uploads and downloads)."""
import duckdb,sys,glob,os,csv,pandas as pd,numpy as np,time
R,A,V,O=sys.argv[1:5]; t0=time.time(); c=duckdb.connect(); c.execute("SET preserve_insertion_order=false"); c.execute("SET temp_directory='/tmp/duck'")
L=lambda *a:print(round(time.time()-t0),*a,flush=True)
def header(f):
    with open(f'{R}/{f}.csv',newline='',encoding='utf8',errors='replace') as h: return [x.strip() for x in next(csv.reader(h))]
H={f:header(f) for f in ('logon','device','file','email','http')}; print('headers',H,flush=True)
def rd(f,want,where=''):
    s=','.join(f"'{k}':'VARCHAR'" for k in H[f])
    return f"""(SELECT strptime(date,'%m/%d/%Y %H:%M:%S') ts,{want} FROM read_csv('{R}/{f}.csv',header=true,delim=',',quote='"',escape='"',columns={{{s}}},max_line_size=20000000) {where})"""
has=lambda f,col:col in H[f]
OFF="(hour(ts)<7 OR hour(ts)>=19 OR dayofweek(ts) IN (0,6))"; K='"user" u,CAST(ts AS DATE) d'
c.execute(f"""CREATE TABLE logon AS SELECT "user" u,CAST(ts AS DATE) d,ts,pc,activity FROM {rd('logon','"user",pc,activity')}"""); L('logon',c.execute('select count(*) from logon').fetchone())
c.execute("CREATE TABLE firstpc AS SELECT u,pc,min(d) fd FROM logon GROUP BY 1,2")
q={}
q['logon']=f"""SELECT l.u,l.d,count(*) FILTER(activity='Logon') n_logon,count(*) FILTER(activity='Logoff') n_logoff,count(*) FILTER(activity='Logon' AND {OFF}) n_logon_off,
 count(DISTINCT l.pc) n_pc,count(DISTINCT l.pc) FILTER(f.fd=l.d) n_new_pc,min(hour(ts)*60+minute(ts)) first_min,max(hour(ts)*60+minute(ts)) last_min FROM logon l JOIN firstpc f ON l.u=f.u AND l.pc=f.pc GROUP BY 1,2"""
q['device']=f"""SELECT {K},count(*) FILTER(activity='Connect') n_dev,count(*) FILTER(activity='Connect' AND {OFF}) n_dev_off,count(DISTINCT pc) n_dev_pc FROM {rd('device','"user",pc,activity')} GROUP BY 1,2"""
fx=[]; fw=['"user"','filename']
if has('file','to_removable_media'): fx+=["count(*) FILTER(to_removable_media='True') n_file_to_usb","count(*) FILTER(from_removable_media='True') n_file_from_usb"]; fw+=['to_removable_media','from_removable_media']
if has('file','activity'): fx+=["count(*) FILTER(activity ILIKE '%write%') n_file_write","count(*) FILTER(activity ILIKE '%copy%') n_file_copy","count(*) FILTER(activity ILIKE '%delete%') n_file_delete"]; fw+=['activity']
q['file']=f"""SELECT {K},count(*) n_file,count(*) FILTER({OFF}) n_file_off,count(DISTINCT filename) n_file_uniq,count(*) FILTER(lower(filename) LIKE '%.exe') n_file_exe,
 count(*) FILTER(regexp_matches(lower(filename),'\\.(doc|pdf|txt)$')) n_file_doc,count(*) FILTER(regexp_matches(lower(filename),'\\.(zip|jpg)$')) n_file_oth{''.join(','+x for x in fx)} FROM {rd('file',','.join(fw))} GROUP BY 1,2"""
RC="concat_ws(';',\"to\",cc,bcc)"
ew="WHERE activity='Send'" if has('email','activity') else ''
q['email']=f"""SELECT {K},count(*) n_mail,count(*) FILTER({OFF}) n_mail_off,sum(TRY_CAST(size AS DOUBLE)) mail_size,sum(CASE WHEN TRY_CAST(attachments AS INT) IS NOT NULL THEN TRY_CAST(attachments AS INT) WHEN attachments IS NULL OR attachments='' THEN 0 ELSE len(string_split(attachments,';')) END) mail_att,
 sum(len(string_split({RC},';'))) mail_rcpt,count(*) FILTER({RC} <> '' AND len(string_split({RC},'@')) > len(string_split({RC},'@dtaa.com'))) n_mail_ext0,
 count(*) FILTER("from" NOT LIKE '%@dtaa.com') n_mail_personal,count(*) FILTER(bcc IS NOT NULL AND bcc<>'') n_mail_bcc
 FROM {rd('email','"user","to",cc,bcc,"from",size,attachments'+(',activity' if ew else ''),ew)} GROUP BY 1,2"""
hx=''; hw='"user",url'
if has('http','activity'): hx=",count(*) FILTER(act ILIKE '%upload%') web_upload,count(*) FILTER(act ILIKE '%download%') web_download"; hw+=',activity'
q['http']=f"""SELECT u,d,count(*) n_web,count(*) FILTER({OFF}) n_web_off,count(DISTINCT dom) n_dom,
 count(*) FILTER(dom IN ('dropbox.com','drive.google.com','mega.co.nz','account.live.com')) web_cloud,
 count(*) FILTER(dom IN ('wikileaks.org','freedom.press','theintercept.com')) web_leak,
 count(*) FILTER(dom IN ('indeed.com','monster.com','careerbuilder.com','simplyhired.com')) web_job,
 count(*) FILTER(dom IN ('facebook.com','twitter.com','plus.google.com','instagr.am','instagram.com','flickr.com','linkedin.com','reddit.com')) web_social,
 count(*) FILTER(dom LIKE '%keylog%' OR dom LIKE '%spy%' OR dom LIKE '%hack%' OR dom IN ('webwatchernow.com','actionalert.com','relytec.com','refog.com','wellresearchedreviews.com','softactivity.com','spectorsoft.com')) web_hack{hx}
 FROM (SELECT "user" u,CAST(ts AS DATE) d,ts,{'activity act,' if hx else ''}regexp_replace(regexp_extract(lower(url),'^[a-z]+://([^/:]+)',1),'^www\\.','') dom FROM {rd('http',hw)}) GROUP BY 1,2"""
T=None
for k,s in q.items():
    x=c.execute(s).df(); L(k,x.shape,int(x[x.columns[2]].sum())); T=x if T is None else T.merge(x,on=['u','d'],how='outer')
T['d']=pd.to_datetime(T.d); T['no_logon']=T.n_logon.isna().astype(int)
T['first_min']=T.first_min.fillna(T.first_min.median()); T['last_min']=T.last_min.fillna(T.last_min.median()); T=T.fillna(0); T['weekend']=(T.d.dt.dayofweek>=5).astype(int)
ld=sorted(glob.glob(R+'/LDAP/*.csv')); LD=pd.concat([pd.read_csv(f,dtype=str).assign(m=os.path.basename(f)) for f in ld]).sort_values('m')
org=['role','business_unit','functional_unit','department','team','supervisor']; print('users whose attribute changes over time',{o:int((LD.groupby('user_id')[o].nunique()>1).sum()) for o in org})
LD=LD.drop_duplicates('user_id')[['user_id']+org]; P=pd.read_csv(R+'/psychometric.csv')[['user_id','O','C','E','A','N']]
T=T.merge(P,left_on='u',right_on='user_id',how='left').drop(columns='user_id').merge(LD,left_on='u',right_on='user_id',how='left').drop(columns='user_id')
I=pd.read_csv(A+'/insiders.csv',dtype=str); I['dataset']=I.dataset.str.strip(); I=I[I.dataset==V]; print('insiders listed',len(I),I.scenario.value_counts().to_dict())
T['scenario']=T.u.map(dict(zip(I.user,I.scenario.astype(int)))).fillna(0).astype(int); mal=set(); miss=[]
for _,r in I.iterrows():
    p=glob.glob(f'{A}/r{V}-{r.scenario}/{r.details}') or glob.glob(f'{A}/{r.details}') or glob.glob(f'{A}/**/{r.details}',recursive=True)
    if not p: miss.append(r.details); continue
    for line in open(p[0],encoding='utf8',errors='replace'):
        z=line.split(',',4)
        if len(z)>3 and z[3].strip('" ')==r.user:
            try: mal.add((r.user,pd.to_datetime(z[2].strip('" '),format='%m/%d/%Y %H:%M:%S').normalize()))
            except ValueError: pass
print('answer files missing',miss[:10],len(miss))
T['mal']=[int((u,d) in mal) for u,d in zip(T.u,T.d)]
print('rows',len(T),'users',T.u.nunique(),'insiders',T[T.scenario>0].u.nunique(),'malicious days',T.mal.sum(),'listed',len(mal),T[T.mal==1].scenario.value_counts().to_dict(),'NaN',int(T.isna().sum().sum()),'dates',T.d.min(),T.d.max())
print(T.describe().T[['mean','max']].round(2).to_string()); T.to_pickle(O); L('done',os.path.getsize(O))
