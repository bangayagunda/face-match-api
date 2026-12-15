from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException

from face_engine import FaceEngine


engine = None

MAX_FILE_SIZE = 10 * 1024 * 1024

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png"
}

# IMPORTANT:
# This is an example threshold only.
# Calibrate it using your FaceEngine model and test dataset.
SIMILARITY_THRESHOLD = 0.50


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine

    engine = FaceEngine()

    yield

    engine = None


app = FastAPI(
    title="Face Comparison API",
    description="Self-hosted facial image comparison",
    version="1.1.0",
    lifespan=lifespan
)


async def read_image(file: UploadFile):

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Only JPEG and PNG images are supported"
        )

    data = await file.read(MAX_FILE_SIZE + 1)

    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds 10 MB"
        )

    if not data:
        raise HTTPException(
            status_code=400,
            detail="Empty image"
        )

    return data


@app.get("/")
def home():
    return {
        "success": True,
        "message": "Face Comparison API is running",
        "version": "1.1.0"
    }


@app.get("/health")
def health():
    return {
        "success": True,
        "engine_loaded": engine is not None
    }


@app.post("/api/v1/face-match")
async def face_match(
    aadhaar_image: UploadFile = File(...),
    live_image: UploadFile = File(...)
):

    try:
        # Read uploaded images
        aadhaar_data = await read_image(aadhaar_image)
        live_data = await read_image(live_image)

        # Compare facial embeddings
        score = engine.compare(
            aadhaar_data,
            live_data
        )

        score = float(score)

        # Validate similarity score
        if not -1.0 <= score <= 1.0:
            raise ValueError(
                "Invalid cosine similarity score"
            )

        # Calculate percentage for display only
        similarity_percentage = round(
            score * 100,
            2
        )

        # Determine match using configured threshold
        is_match = score >= SIMILARITY_THRESHOLD

        # Determine result
        result = (
            "SAME_PERSON"
            if is_match
            else "DIFFERENT_PERSON"
        )

        # Response message
        message = (
            "Facial similarity is above the configured threshold."
            if is_match
            else "Facial similarity is below the configured threshold."
        )

        return {
            "success": True,
            "similarity_score": round(score, 4),
            "similarity_percentage": similarity_percentage,
            "score_type": "cosine_similarity",
            "threshold": SIMILARITY_THRESHOLD,
            "match": is_match,
            "result": result,
            "message": message
        }

    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Face comparison failed"
        )