
from pathlib import Path

from fastapi.responses import PlainTextResponse
from fastapi import APIRouter
import shutil
import asyncio
import sys
import traceback


BASE_DIR = Path(__file__).resolve().parent.parent  # Points to webapp root
BACKEND_DIR = BASE_DIR / "backend"  

output_ply_file = BACKEND_DIR /"temp/PLY_output/model.ply"

output_ply_file_optimized = BACKEND_DIR /"temp/PLY_output_optimized/model.ply"

output_ply_file_original = BACKEND_DIR /"temp/PLY_output_original/model.ply"


GS_INPUT_dir=BACKEND_DIR / "temp/GS_input"


print(f"BASE_DIR: {BASE_DIR}")
print(f"BACKEND_DIR: {BACKEND_DIR}")


COLMAP_OUTPUT = Path("temp/colmap_output")
all_received_images_dir = Path("temp/uploaded_images")


GS_INPUT = Path("temp/GS_input")

uploaded_images = Path("temp/uploaded_images")


GS_INPUT.mkdir(parents=True, exist_ok=True)

GaussianSplatting=APIRouter()

images_dir = COLMAP_OUTPUT / "undistorted_images/images"

images_sparse = COLMAP_OUTPUT / "undistorted_images/sparse"



async def GS_Input_Prep(source_dir: str, destination_dir: str):
    """
    Reads all files from the source directory and copies them to the destination directory.
    """
    try:
        source_path = Path(source_dir)
        destination_path = Path(destination_dir)

        if not source_path.exists() or not source_path.is_dir():
            raise FileNotFoundError(f"Source directory '{source_dir}' does not exist or is not a directory.")

        destination_path.mkdir(parents=True, exist_ok=True)

        for file in source_path.iterdir():
            if file.is_file():  
                destination_file = destination_path / file.name
                shutil.copy(file, destination_file)
                print(f"Copied: {file} -> {destination_file}")

        print("All files have been copied successfully.")

    except Exception as e:
        print(f"An error occurred: {e}")





@GaussianSplatting.get("/files-copying")
async def start_splatting():
    # Images copying
    await GS_Input_Prep(str(images_dir), str(GS_INPUT / "images"))

    # Cameras and bin files copying
    await GS_Input_Prep(str(images_sparse), str(GS_INPUT / "sparse" / "0"))

    return {"message": "Files copied successfully."}




async def run_gaussian_splatting(dataset_path: Path, output_path: Path):
    try:
        python_exec = sys.executable

        output_dir = output_path.parent 
        output_dir.mkdir(parents=True, exist_ok=True)

        train_cmd = [
            python_exec,
                "-u",  

            "train.py",
            "-s",
            str(dataset_path),
            "-m",
            str(output_dir), 
            "--iterations",
            "1000", #GS hardcoded number of iterations 
            "--test_iterations",
            "1000" #GS hardcoded number of iterations
        ]
        train_process = await asyncio.create_subprocess_exec(
            *train_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(BACKEND_DIR)+"/third_party_lib/gaussian-splatting/"
        )

        print("[Gaussian Splatting] Starting training process...")
        async for line in train_process.stdout:
            decoded_line = line.decode().strip()
            print(f"[Gaussian Splatting] {decoded_line}")  # Log each line of stdout




        print("[Gaussian Splatting] Training completed successfully.")

    except Exception as e:
        print(f"Error during Gaussian Splatting: {e}")
        traceback.print_exc()





async def run_gaussian_splatting_original(dataset_path: Path, output_path: Path):
    try:
        python_exec = sys.executable

        output_dir = output_path.parent 
        output_dir.mkdir(parents=True, exist_ok=True)

        train_cmd = [
            python_exec,
                "-u",  # <-- this flag for unbuffered output

            "train_normal.py",
            "-s",
            str(dataset_path),
            "-m",
            str(output_dir), 
            "--iterations",
            "1000", #GS hardcoded number of iterations 
            "--test_iterations",
            "1000" #GS hardcoded number of iterations
        ]
        train_process = await asyncio.create_subprocess_exec(
            *train_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(BACKEND_DIR)+"/third_party_lib/gaussian-splatting/"
        )

        # Process stdout line by line for real-time logging
        print("[Gaussian Splatting] Starting training process...")
        async for line in train_process.stdout:
            decoded_line = line.decode().strip()
            print(f"[Gaussian Splatting] {decoded_line}")  # Log each line of stdout

        


        print("[Gaussian Splatting] Training completed successfully.")

    except Exception as e:
        print(f"Error during Gaussian Splatting: {e}")
        traceback.print_exc()




@GaussianSplatting.get("/run-gaussian-splatting", response_class=PlainTextResponse)
async def run_gaussian_splatting_API(): 
    await run_gaussian_splatting(GS_INPUT_dir, output_ply_file_optimized)
    return "Gaussian Splatting process finished successfully!"



@GaussianSplatting.get("/run-gaussian-splatting-original", response_class=PlainTextResponse)
async def run_gaussian_splatting_API_original(): 
    await run_gaussian_splatting_original(GS_INPUT_dir, output_ply_file_original)
    return "Gaussian Splatting process finished successfully!"





@GaussianSplatting.delete("/clear-temp", response_class=PlainTextResponse)
async def clear_temp_folder():

    try:
        temp_dir = BACKEND_DIR / "temp"

        if not temp_dir.exists():
            return PlainTextResponse("Temp directory does not exist.", status_code=404)

        # Iterate and delete everything inside temp
        for item in temp_dir.iterdir():
            if item.is_file():
                item.unlink()  
            elif item.is_dir():
                shutil.rmtree(item) 

        return PlainTextResponse("Temp directory cleared successfully!")

    except Exception as e:
        traceback.print_exc()
        return PlainTextResponse(f"Error clearing temp directory: {e}", status_code=500)
