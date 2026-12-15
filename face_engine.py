import cv2
import numpy as np
from insightface.app import FaceAnalysis


class FaceEngine:

    def __init__(self):
        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )

        self.app.prepare(
            ctx_id=-1,
            det_size=(640, 640)
        )

    def extract_embedding(self, image_bytes):

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError("Invalid image")

        height, width = image.shape[:2]

        if width < 100 or height < 100:
            raise ValueError("Image resolution too small")

        if width * height > 20_000_000:
            raise ValueError("Image resolution too large")

        faces = self.app.get(image)

        if len(faces) != 1:
            raise ValueError(
                "Image must contain exactly one detectable face"
            )

        embedding = faces[0].normed_embedding

        if not np.isfinite(embedding).all():
            raise ValueError("Invalid face embedding")

        return embedding

    def compare(self, image1, image2):

        embedding1 = self.extract_embedding(image1)
        embedding2 = self.extract_embedding(image2)

        similarity = float(
            np.dot(embedding1, embedding2)
        )

        return round(similarity, 4)