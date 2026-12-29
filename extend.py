from lm import *
Path('extra.csv').write_text('',encoding='ascii')
for n in ['AdamW','Muon','NorMuon','Muon2']:
    for lr in ([.012,.02] if n=='AdamW' else [.0015,.08]):
        r=run(n,0 if n=='AdamW' else 5,lr,101,True)
        print(n,lr,r,flush=True)
        with open('extra.csv','a',newline='') as f: csv.writer(f).writerow([n,0 if n=='AdamW' else 5,lr,r])
