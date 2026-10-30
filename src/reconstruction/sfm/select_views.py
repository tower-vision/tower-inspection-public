from pathlib import Path

def select_view(dirrecion : str) -> list[str, str]:
    
    carpeta = Path(dirrecion)
    
    lista_imgs = []
    
    for archivo in carpeta.glob('*JPG'):
        
        lista_imgs.append((archivo, archivo.stem))
    
    return lista_imgs
    