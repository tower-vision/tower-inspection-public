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

def match_features(keypoints_a, descriptors_a, keypoints_b, descriptors_b, ratio : float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    
    buenos = []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    
    matches = bf.knnMatch(descriptors_a, descriptors_b, k=2) # devuelve los pares de descriptores mas parecidos (1 match x cada descriptor de a)
    
    for par in matches: # filtramos los matches que cumplan el ratio test
        
        if len(par) < 2:
            continue
        
        m, n = par
        
        if m.distance < ratio * n.distance:
            buenos.append(m)  

    pts_a = np.float32([keypoints_a[m.queryIdx].pt for m in buenos])
    pts_b = np.float32([keypoints_b[m.trainIdx].pt for m in buenos])

    return pts_a, pts_b

def match_all(features : dict, k : int = 1):

    matches = {}
    
    id_imgs = sorted(features)
    N = len(id_imgs)
    
    for img in range(N):
        
        for img2 in range(img + 1, min(img+k+1, N)):
            
            matches[(id_imgs[img], id_imgs[img2])] = match_features(features[id_imgs[img]][0], features[id_imgs[img]][1], features[id_imgs[img2]][0], features[id_imgs[img2]][1])
    
    return matches
        
datos = select_view('data/raw/T02/panoramic')

features = extract_features(datos[:2])

print(match_all(features))

