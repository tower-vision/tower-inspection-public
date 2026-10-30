import cv2
import numpy as np
from .select_views import select_view

def extract_features(lista_images : list[str, str], Fx : int = 0.25, Fy : int = 0.25) -> dict[str| tuple]:
    
    datos_images = {}
    
    sift = cv2.SIFT_create()
    
    for ruta, id in lista_images:
        
        img = cv2.imread(str(ruta)) # abro la img
        
        if img is None:
            continue
        
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # la paso a escala de grises
        gris = cv2.resize(gris, None, fx=Fx, fy=Fy) # reduzco la imagen
        
        datos = sift.detectAndCompute(gris, None) # detecto features y calculo descriptores
        
        datos_images[id] = (datos[0], datos[1])
    
    return datos_images

datos = select_view('data/raw/T02/panoramic')

print(extract_features(datos[:2]))

def match_features(keypoints_a, descriptors_a, keypoints_b, descriptors_b):
    
    buenos = []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    
    matches = bf.knnMatch(descriptors_a, descriptors_b, k=2)
    
    for m, n in matches:
        
        if m.distance < 0.75 * n.distance:
            buenos.append(m)  

    pts_a = np.float32([keypoints_a[m.queryIdx].pt for m in buenos])
    pts_b = np.float32([keypoints_b[m.trainIdx].pt for m in buenos])

    return pts_a, pts_b