from fastapi import FastAPI, UploadFile, File
from typing import List
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil

from colmap import incremental_three_d_GS_router

from gaussian_splatting import GaussianSplatting



app = FastAPI()

app.include_router(incremental_three_d_GS_router)
app.include_router(GaussianSplatting)


# Allow CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



UPLOAD_DIR = "temp/uploaded_images"

# Make sure the folder exists
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/upload_images")
async def upload_images(files: List[UploadFile] = File(...)):
    results = []
    for file in files:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        results.append({
            "filename": file.filename,
            "saved_to": file_path
        })
    return {"uploaded": results}

