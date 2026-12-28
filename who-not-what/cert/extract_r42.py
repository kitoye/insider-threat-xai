"""CERT r4.2 -> one row per user and active day. Usage: extract.py ROOT ANSWERS OUT"""
import duckdb,sys,glob,os,pandas as pd,numpy as np,time
R,A,O=sys.argv[1:4]; t0=time.time(); c=duckdb.connect(); c.execute("SET preserve_insertion_order=false"); c.execute("SET temp_directory='/tmp/duck'")
L=lambda *a:print(round(time.time()-t0),*a,flush=True)
def rd(f,cols,want):
    s=','.join(f"'{k}':'VARCHAR'" for k in cols); return f"(SELECT strptime(date,'%m/%d/%Y %H:%M:%S') ts,{want} FROM read_csv('{R}/{f}.csv',header=true,delim=',',quote='\"',escape='\"',columns={{{s}}},max_line_size=20000000))"
OFF="(hour(ts)<7 OR hour(ts)>=19 OR dayofweek(ts) IN (0,6))"; K='"user" u,CAST(ts AS DATE) d'
c.execute(f"""CREATE TABLE logon AS SELECT "user" u,CAST(ts AS DATE) d,ts,pc,activity FROM {rd('logon',['id','date','user','pc','activity'],'"user",pc,activity')}"""); L('logon',c.execute('select count(*) from logon').fetchone())
c.execute("CREATE TABLE firstpc AS SELECT u,pc,min(d) fd FROM logon GROUP BY 1,2")
q={}
q['logon']=f"""SELECT l.u,l.d,count(*) FILTER(activity='Logon') n_logon,count(*) FILTER(activity='Logoff') n_logoff,count(*) FILTER(activity='Logon' AND {OFF}) n_logon_off,
 count(DISTINCT l.pc) n_pc,count(DISTINCT l.pc) FILTER(f.fd=l.d) n_new_pc,min(hour(ts)*60+minute(ts)) first_min,max(hour(ts)*60+minute(ts)) last_min FROM logon l JOIN firstpc f ON l.u=f.u AND l.pc=f.pc GROUP BY 1,2"""
q['device']=f"""SELECT {K},count(*) FILTER(activity='Connect') n_dev,count(*) FILTER(activity='Connect' AND {OFF}) n_dev_off,count(DISTINCT pc) n_dev_pc FROM {rd('device',['id','date','user','pc','activity'],'"user",pc,activity')} GROUP BY 1,2"""
q['file']=f"""SELECT {K},count(*) n_file,count(*) FILTER({OFF}) n_file_off,count(DISTINCT filename) n_file_uniq,count(*) FILTER(lower(filename) LIKE '%.exe') n_file_exe,
 count(*) FILTER(regexp_matches(lower(filename),'\\.(doc|pdf|txt)$')) n_file_doc,count(*) FILTER(regexp_matches(lower(filename),'\\.(zip|jpg)$')) n_file_oth FROM {rd('file',['id','date','user','pc','filename','content'],'"user",filename')} GROUP BY 1,2"""
q['email']=f"""SELECT {K},count(*) n_mail,count(*) FILTER({OFF}) n_mail_off,sum(TRY_CAST(size AS DOUBLE)) mail_size,sum(TRY_CAST(attachments AS INT)) mail_att,
 sum(len(string_split(concat_ws(';',"to",cc,bcc),';'))) mail_rcpt,count(*) FILTER(concat_ws(';',"to",cc,bcc) <> '' AND regexp_matches(concat_ws(';',"to",cc,bcc),'@(?!dtaa\\.com)')=true) n_mail_ext0,
 count(*) FILTER("from" NOT LIKE '%@dtaa.com') n_mail_personal,count(*) FILTER(bcc IS NOT NULL AND bcc<>'') n_mail_bcc
 FROM {rd('email',['id','date','user','pc','to','cc','bcc','from','size','attachments','content'],'"user","to",cc,bcc,"from",size,attachments')} GROUP BY 1,2""".replace("regexp_matches(concat_ws(';',\"to\",cc,bcc),'@(?!dtaa\\.com)')=true","len(string_split(concat_ws(';',\"to\",cc,bcc),'@')) > len(string_split(concat_ws(';',\"to\",cc,bcc),'@dtaa.com'))")
q['http']=f"""SELECT u,d,count(*) n_web,count(*) FILTER({OFF}) n_web_off,count(DISTINCT dom) n_dom,
 count(*) FILTER(dom IN ('dropbox.com','drive.google.com','mega.co.nz','account.live.com')) web_cloud,
 count(*) FILTER(dom IN ('wikileaks.org','freedom.press','theintercept.com')) web_leak,
 count(*) FILTER(dom IN ('indeed.com','monster.com','careerbuilder.com','simplyhired.com')) web_job,
 count(*) FILTER(dom IN ('facebook.com','twitter.com','plus.google.com','instagr.am','instagram.com','flickr.com','linkedin.com','reddit.com')) web_social,
 count(*) FILTER(dom LIKE '%keylog%' OR dom LIKE '%spy%' OR dom LIKE '%hack%' OR dom IN ('webwatchernow.com','actionalert.com','relytec.com','refog.com','wellresearchedreviews.com','softactivity.com','spectorsoft.com')) web_hack
 FROM (SELECT "user" u,CAST(ts AS DATE) d,ts,regexp_replace(regexp_extract(lower(url),'^[a-z]+://([^/:]+)',1),'^www\\.','') dom FROM {rd('http',['id','date','user','pc','url','content'],'"user",url')}) GROUP BY 1,2"""
T=None
for k,s in q.items():
    x=c.execute(s).df(); L(k,x.shape,int(x[x.columns[2]].sum())); T=x if T is None else T.merge(x,on=['u','d'],how='outer')
T['d']=pd.to_datetime(T.d); miss=T.n_logon.isna(); T['no_logon']=miss.astype(int)
T['first_min']=T.first_min.fillna(T.first_min.median()); T['last_min']=T.last_min.fillna(T.last_min.median()); T=T.fillna(0); T['weekend']=(T.d.dt.dayofweek>=5).astype(int)
ld=sorted(glob.glob(R+'/LDAP/*.csv')); H=pd.concat([pd.read_csv(f).assign(m=os.path.basename(f)) for f in ld]).sort_values('m')
org=['role','business_unit','functional_unit','department','team','supervisor']; print('users whose attribute changes over time',{o:int((H.groupby('user_id')[o].nunique()>1).sum()) for o in org})
H=H.drop_duplicates('user_id')[['user_id']+org]; P=pd.read_csv(R+'/psychometric.csv')[['user_id','O','C','E','A','N']]
T=T.merge(P,left_on='u',right_on='user_id',how='left').drop(columns='user_id').merge(H,left_on='u',right_on='user_id',how='left').drop(columns='user_id')
I=pd.read_csv(A+'/insiders.csv',dtype=str); I=I[I.dataset=='4.2']; T['scenario']=T.u.map(dict(zip(I.user,I.scenario.astype(int)))).fillna(0).astype(int); mal=set()
for _,r in I.iterrows():
    p=glob.glob(f'{A}/r4.2-{r.scenario}/{r.details}') or glob.glob(f'{A}/**/{r.details}',recursive=True)
    for line in open(p[0],encoding='utf8',errors='replace'):
        z=line.split(',',4)
        if len(z)>3 and z[3].strip('" ')==r.user: mal.add((r.user,pd.to_datetime(z[2].strip('" '),format='%m/%d/%Y %H:%M:%S').normalize()))
T['mal']=[int((u,d) in mal) for u,d in zip(T.u,T.d)]
print('rows',len(T),'users',T.u.nunique(),'insiders',T[T.scenario>0].u.nunique(),'malicious days',T.mal.sum(),'listed',len(mal),T[T.mal==1].scenario.value_counts().to_dict(),'NaN',int(T.isna().sum().sum()))
print(T.describe().T[['mean','max']].round(2).to_string()); T.to_pickle(O); L('done',os.path.getsize(O))
