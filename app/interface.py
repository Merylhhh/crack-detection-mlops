PAGE = """<!doctype html><html lang="fr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Détection des fissures</title>
<style>
body{margin:auto;max-width:1080px;padding:5vw;background:#f1f5f7;color:#15344a;font:16px/1.55 system-ui}
header,section{display:flex;gap:15px;align-items:center;flex-wrap:wrap}
header{justify-content:space-between;border-bottom:1px solid #c6d5dc;padding-bottom:18px}
a,b{color:#066c68}h1{font-size:clamp(29px,4vw,46px);letter-spacing:-.04em;margin-bottom:4px}
article,figure{background:white;padding:20px;border-radius:16px;border:1px solid #dae4e8}
figure{flex:1;min-width:210px;margin:0;font-weight:600}
img{display:block;width:100%;height:255px;object-fit:contain;margin-top:14px;background:#eff4f6;border-radius:8px}
img:not([src]){visibility:hidden}
button,input{font:inherit;max-width:100%}button{padding:10px 18px;border:0;border-radius:9px;cursor:pointer;background:#086861;color:white}
#reset{background:#e6eef1;color:#15344a}button:disabled{opacity:.55}
#msg{font-weight:600}small{display:block;overflow-wrap:anywhere}#msg.error{color:#ac302c}
</style>
<header><b>VISION INDUSTRIELLE &nbsp; / &nbsp; Inspection de surface</b><a href="/docs">Documentation API</a></header>
<h1>Détection des fissures</h1>
<p>Choisis une photo de surface au format JPEG ou PNG. Limites de 10 Mio et 16 mégapixels.</p>
<article><section><input id="file" type="file" aria-label="Image à analyser">
<button id="run">Analyser</button><button id="reset">Réinitialiser</button></section>
<p id="msg" role="status">En attente d’une image</p><small id="versions"></small></article>
<br><section>
<figure>01 &nbsp; Image originale<img id="original" alt="Aperçu"></figure>
<figure>02 &nbsp; Masque U-Net<img id="mask" alt="Masque binaire"></figure>
<figure>03 &nbsp; Superposition<img id="overlay" alt="Fissures en rouge"></figure>
</section><p>La surface estimée correspond à la proportion de pixels classés comme fissure.</p>
<script>
const el=id=>document.getElementById(id);
let url;
function statusText(text,err=false){el('msg').textContent=text;el('msg').className=err?'error':''}
function clearImages(){
 if(url)URL.revokeObjectURL(url);
 for(const id of ['original','mask','overlay'])el(id).removeAttribute('src');
 el('versions').textContent='';
 statusText('En attente d’une image')
}
el('reset').onclick=()=>{el('file').value='';clearImages()};
el('file').onchange=()=>{
 clearImages();const f=el('file').files[0];if(!f)return;
 statusText('Fichier sélectionné · '+f.name);
 if(['image/jpeg','image/png'].includes(f.type)&&f.size<=10485760)
 el('original').src=url=URL.createObjectURL(f);
};
el('run').onclick=async()=>{
 const f=el('file').files[0];if(!f)return statusText('Choisis une image.',true);
 const data=new FormData();data.append('file',f);
 for(const id of ['run','file','reset'])el(id).disabled=true;
 statusText('Analyse en cours…');
 try{
 const r=await fetch('/predict',{method:'POST',body:data});
 const j=await r.json();if(!r.ok)throw Error(j.detail);
 const c=j.classification,s=j.segmentation;
 statusText((c.label==='Positive'?'Fissure détectée':'Aucune fissure détectée')+
 ' · Confiance '+(100*c.confidence).toFixed(2)+' % · Surface estimée '+s.crack_percentage+' %');
 el('versions').textContent='ResNet-18 '+c.model_version+' · U-Net '+s.model_version;
 for(const id of ['mask','overlay'])el(id).src='data:image/png;base64,'+s[id];
 }catch(e){statusText(e.message,true)}
 finally{for(const id of ['run','file','reset'])el(id).disabled=false}
};
</script></html>"""
