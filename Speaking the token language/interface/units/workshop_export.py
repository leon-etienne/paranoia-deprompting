"""Read only workshop-created PNG sets. Build portable archives with relative paths."""
import io,json,html,zipfile
from fastapi import HTTPException, Response
from PIL import Image
from pydantic import BaseModel,Field
from typing import Annotated
from units.workshop_results import OUT

class Bundle(BaseModel):
    runs:list[Annotated[str,Field(pattern=r"^[a-f0-9]{24}$")]]=Field(min_length=1,max_length=2)

def bundle(body:Bundle):
    buf=io.BytesIO()
    manifest=[]
    columns=[]
    with zipfile.ZipFile(buf,"w") as archive:
        for index,key in enumerate(body.runs):
            folder=OUT/key
            files=sorted(folder.glob("*.png"))
            if len(files)!=4 or folder.is_symlink() or folder.resolve().parent!=OUT.resolve():
                raise HTTPException(404,"Image set is unavailable.")
            images=[]
            for file in files:
                if file.is_symlink() or file.resolve().parent!=folder.resolve():
                    raise HTTPException(404,"Invalid file.")
                with Image.open(file) as im:
                    info=im.info
                    seed=int(info["seed"])
                    if not images:
                        entry=dict(model=info["model"],ids=json.loads(info["ids"]),tokens=info["tokens"],decoded=info.get("decoded"),
                                   size=im.width,steps=int(info.get("steps",1)),guidance=float(info.get("guidance",0)),
                                   framing=info.get("framing","CLIP"),images=images)
                        manifest.append(entry)
                name=f"run-{index+1}/{file.name}"
                archive.write(file,name)
                images.append(dict(seed=seed,file=name))
            images.sort(key=lambda image: image["seed"])
            columns.append("<section><h2>"+html.escape(entry["model"])+"</h2><p>"+html.escape(entry["tokens"])+
                           "</p><small>"+str(entry["ids"])+"</small></section>")
        sheet="""<!doctype html><meta charset="utf-8"><title>UNITS experiment</title>
<style>body{font:16px system-ui;max-width:980px;margin:auto}main{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
section,figure{min-width:0;overflow-wrap:anywhere;break-inside:avoid;margin:0}img{width:100%} @media print{img{max-height:17vh;object-fit:contain}}</style>
<h1>UNITS · image sets</h1><main>"""+"".join(columns)
        if len(columns)==1:sheet+="<section></section>"
        for i in range(4):
            for entry in manifest:
                image=entry["images"][i]
                sheet+=f'<figure><img src="{image["file"]}"><figcaption>Seed {image["seed"]}</figcaption></figure>'
        archive.writestr("comparison.html",sheet+"</main>")
        archive.writestr("experiment.json",json.dumps(manifest,ensure_ascii=False,indent=2))
    return Response(buf.getvalue(),media_type="application/zip")
