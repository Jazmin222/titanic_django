from django.shortcuts import render
import pickle
import numpy as np
import os

# Ruta al modelo entrenado (ajustada para Render)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'modelo_titanic.pkl')

with open(MODEL_PATH, 'rb') as f:
    modelo = pickle.load(f)

def home(request):
    return render(request, 'prediccion/index.html')

def predecir(request):
    if request.method == 'POST':
        nombre = request.POST.get('nombre')
        clase = int(request.POST.get('clase'))
        sexo = int(request.POST.get('sexo'))
        edad = float(request.POST.get('edad'))
        millonario = int(request.POST.get('millonario'))

        datos = np.array([[clase, sexo, edad, millonario]])
        prediccion = modelo.predict(datos)[0]

        resultado = "🟢 ¡Sobreviviste!" if prediccion == 1 else "🔴 Falleciste..."

        return render(request, 'prediccion/resultado.html', {
            'nombre': nombre,
            'resultado': resultado
        })
    return render(request, 'prediccion/index.html')
