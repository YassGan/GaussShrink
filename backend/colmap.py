from pathlib import Path
from fastapi import APIRouter
import subprocess

import pycolmap
import logging





incremental_three_d_GS_router=APIRouter()

#In case we want to treat the images in batches
IMG_BATCH_SIZE = 5


COLMAP_OUTPUT="temp/colmap_output"



from pathlib import Path

# Path objects
COLMAP_OUTPUT = Path("temp/colmap_output")
all_received_images_dir = Path("temp/uploaded_images")

COLMAP_OUTPUT.mkdir(parents=True, exist_ok=True)
all_received_images_dir.mkdir(parents=True, exist_ok=True)

database_path = COLMAP_OUTPUT / "database.db"
sparse_output_path = COLMAP_OUTPUT / "sparse"
undistorted_image_dir = COLMAP_OUTPUT / "undistorted_images"
output_ply_file = COLMAP_OUTPUT / "PLY_output/model.ply"

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)




def convert_model_to_ply():
    """Converts the COLMAP model to .ply format."""
    print("[Pipeline] Converting COLMAP model to .ply format...")
    input_dir = undistorted_image_dir / "sparse"
    output_ply_file.parent.mkdir(parents=True, exist_ok=True)
    if output_ply_file.exists():
        output_ply_file.unlink()
    subprocess.run([
        "colmap", "model_converter",
        "--input_path", str(input_dir),
        "--output_path", str(output_ply_file),
        "--output_type", "PLY"
    ], check=True)
    print(f"------> .ply model exported to: {output_ply_file}")
    return f".ply export completed: {output_ply_file}"



def run_initial_reconstruction():
    """Performs the initial SfM reconstruction and undistorts images using GPU where applicable."""
    logger.info("Running initial feature extraction...")
    sift_extraction_options = pycolmap.SiftExtractionOptions(
        gpu_index="-1",  # Use all available GPUs
    )
    try:
        pycolmap.extract_features(
            database_path=str(database_path),
            image_path=str(all_received_images_dir),
            sift_options=sift_extraction_options,
            device=pycolmap.Device.auto  # Use GPU if available, else CPU
        )
    except Exception as e:
        logger.error(f"Feature extraction failed: {e}")
        raise

    logger.info("Running initial feature matching...")
    sift_matching_options = pycolmap.SiftMatchingOptions(
        gpu_index="-1",  # Use all available GPUs
        max_num_matches=32768
    )
    try:
        pycolmap.match_exhaustive(
            database_path=str(database_path),
            sift_options=sift_matching_options,
            device=pycolmap.Device.auto
        )
    except Exception as e:
        logger.error(f"Feature matching failed: {e}")
        raise

    logger.info("Running initial incremental mapping...")
    try:
        maps = pycolmap.incremental_mapping(
            database_path=str(database_path),
            image_path=str(all_received_images_dir),
            output_path=str(sparse_output_path)
        )
        maps[0].write(str(sparse_output_path / "0"))
        logger.info("Initial reconstruction completed.")
    except Exception as e:
        logger.error(f"Incremental mapping failed: {e}")
        raise

    logger.info("Undistorting initial images...")
    try:
        subprocess.run([
            "colmap", "image_undistorter",
            "--image_path", str(all_received_images_dir),
            "--input_path", str(sparse_output_path / "0"),
            "--output_path", str(undistorted_image_dir),
            "--output_type", "COLMAP"
        ], check=True, timeout=600)
        logger.info(f"Images undistorted. Use undistorted images and sparse model in {undistorted_image_dir} for Gaussian Splatting.")
    except subprocess.CalledProcessError as e:
        logger.error(f"Image undistortion failed: {e}")
        raise
    except subprocess.TimeoutExpired:
        logger.error("Image undistortion timed out after 600 seconds.")
        raise

    try:
        convert_model_to_ply()
    except Exception as e:
        logger.error(f"Model conversion to PLY failed: {e}")
        raise


# Function to process new images
def process_new_images(new_images):
    """Processes newly added images and updates the reconstruction."""
    if not new_images:
        return
    print(f"-----> Processing {len(new_images)} new images...")
    print("-----> Undistorting new images...")
    subprocess.run([
        "colmap", "image_undistorter",
        "--image_path", str(all_received_images_dir),
        "--input_path", str(sparse_output_path / "0"),
        "--output_path", str(undistorted_image_dir),
        "--output_type", "COLMAP"
    ], check=True)

    # Update reconstruction with all images (original pipeline)
    pycolmap.extract_features(database_path, all_received_images_dir)
    pycolmap.match_exhaustive(database_path)
    maps = pycolmap.incremental_mapping(database_path, all_received_images_dir, sparse_output_path)
    maps[0].write(sparse_output_path / "0")

    convert_model_to_ply()





##This endpoint is used to create the folder and update the SfM reconstruction as new images arrive.
@incremental_three_d_GS_router.get("/process-gs-images")
async def process_new_images_rest():
    """Monitors the folder and updates the SfM reconstruction as new images arrive."""
    try:
        all_received_images = list(all_received_images_dir.iterdir())
        print("All received images:", [img.name for img in all_received_images])

        new_images = [img for img in  all_received_images]

        if not new_images:
            return {"status": "ok", "message": "No new images detected."}

        new_images_sorted = sorted(new_images, key=lambda x: x.name)
        images_to_process = new_images_sorted[:IMG_BATCH_SIZE]
        print(f"New images to process ({len(images_to_process)}): {[img.name for img in images_to_process]}")
        try:
            if not (sparse_output_path / "0").exists():
                run_initial_reconstruction()
                reconstruction_message = "First reconstruction is ready to be viewed."
            else:
                if not list(undistorted_image_dir.glob("sparse/0/*")):
                    process_new_images(images_to_process)
                    reconstruction_message = "New 3D reconstruction is ready to be viewed."
                else:
                    reconstruction_message = "Initial reconstruction already exists. Skipping initialization."
        except Exception as e:
            return {"status": "error", "message": f"Error during reconstruction or image processing: {e}"}

        return {
            "status": "ok",
            "message": f"{len(images_to_process)} new images processed.",
            "reconstruction": reconstruction_message
        }

    except Exception as e:
        return {"status": "error", "message": f"Error in endpoint: {e}"}


