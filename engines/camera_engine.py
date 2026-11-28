from __future__ import annotations

import cv2
import numpy as np


class CameraEngine:
    """OpenCV-based camera correction and depth composition helpers."""

    def undistort(
        self,
        image: np.ndarray,
        camera_matrix: np.ndarray,
        distortion: np.ndarray,
    ) -> np.ndarray:
        return cv2.undistort(image, camera_matrix, distortion)

    def perspective(
        self,
        image: np.ndarray,
        source_points: np.ndarray,
        destination_points: np.ndarray,
    ) -> np.ndarray:
        transform = cv2.getPerspectiveTransform(
            source_points.astype(np.float32),
            destination_points.astype(np.float32),
        )
        height, width = image.shape[:2]
        return cv2.warpPerspective(image, transform, (width, height))

    def vertical_lines(self, image: np.ndarray) -> list[list[tuple[int, int]]]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=100,
            minLineLength=max(20, min(image.shape[:2]) // 8),
            maxLineGap=20,
        )
        if lines is None:
            return []
        vertical: list[list[tuple[int, int]]] = []
        for line in lines[:, 0]:
            x1, y1, x2, y2 = map(int, line)
            if abs(x2 - x1) <= abs(y2 - y1) * 0.35:
                vertical.append([(x1, y1), (x2, y2)])
        return vertical

    def apply_depth(
        self,
        image: np.ndarray,
        depth: np.ndarray,
        dof: float = 0.15,
        shadow: float = 0.11,
        lift: float = 5.0,
        invert: bool = False,
    ) -> np.ndarray:
        height, width = image.shape[:2]
        if depth.shape[:2] != (height, width):
            depth = cv2.resize(
                depth,
                (width, height),
                interpolation=cv2.INTER_CUBIC,
            )
        z = depth.astype(np.float32) / 255.0
        if invert:
            z = 1.0 - z
        z = cv2.GaussianBlur(z, (21, 21), 0)

        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.8, sigmaY=1.8)
        far = (np.clip((0.40 - z) / 0.40, 0, 1) ** 2 * dof)[..., None]
        mixed = image.astype(np.float32) * (1 - far) + blurred.astype(np.float32) * far

        lab = cv2.cvtColor(
            np.clip(mixed, 0, 255).astype(np.uint8),
            cv2.COLOR_BGR2LAB,
        ).astype(np.float32)
        light, green, blue = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.25, tileGridSize=(8, 8))
        light = (
            0.78 * light
            + 0.22 * clahe.apply(light.astype(np.uint8)).astype(np.float32)
            + lift
        )
        normalized = np.clip(light / 255.0, 0, 1)
        light *= 1 - shadow * (1 - z) * (1 - normalized**2.2)

        saturation = 1 + (z - 0.5) * 0.06
        green = 128 + (green - 128) * saturation
        blue = 128 + (blue - 128) * saturation
        output = cv2.cvtColor(
            cv2.merge(
                [
                    np.clip(light, 0, 255).astype(np.float32),
                    np.clip(green, 0, 255).astype(np.float32),
                    np.clip(blue, 0, 255).astype(np.float32),
                ]
            ).astype(np.uint8),
            cv2.COLOR_LAB2BGR,
        )

        yy, xx = np.ogrid[:height, :width]
        distance = (
            (xx - width / 2) / max(width / 2, 1)
        ) ** 2 + (
            (yy - height / 2) / max(height / 2, 1)
        ) ** 2
        vignette = 1 - 0.02 * np.clip(distance, 0, 1.5)
        return np.clip(output.astype(np.float32) * vignette[..., None], 0, 255).astype(
            np.uint8
        )
