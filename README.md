# Sistema de recomendación de productos

Proyecto académico de ejemplo para INACAP. Implementa un clasificador de
productos con Python, pandas y scikit-learn, y usa K vecinos más cercanos para
encontrar productos similares según su categoría, precio y descuento.

> El catálogo y la columna `recomendado` son datos sintéticos creados para la
> demostración. La exactitud obtenida con estos datos no representa el
> rendimiento del modelo en ventas o preferencias reales.

## Contenido del repositorio

- `recommendation_system.py`: datos de ejemplo, preparación de características,
  entrenamiento, evaluación y función de recomendaciones.
- `enlace_repositorio.txt`: enlace HTTPS del repositorio para compartir con el
  docente.

## Requisitos

- Python 3.10 o posterior.
- pandas.
- scikit-learn.

## Proceso seguido

### 1. Crear el catálogo de ejemplo

Se organizó un catálogo de 24 productos en un `DataFrame` de pandas. Cada fila
tiene un identificador, nombre, categoría, precio, descuento y una etiqueta
`recomendado` (1 o 0). Esta última etiqueta permite entrenar y medir un
clasificador; no es una valoración real de usuarios.

### 2. Seleccionar y preparar los datos

Las variables predictoras son categoría, precio y descuento. Como la categoría
es texto, `OneHotEncoder` la convierte a columnas numéricas. `StandardScaler`
estandariza precio y descuento para que el precio, por su escala, no domine la
distancia entre productos.

### 3. Separar entrenamiento y prueba

`train_test_split` reserva el 25 % de las filas para la prueba y usa el 75 %
restante para entrenar. `random_state=42` hace reproducible esta separación y
`stratify=y` mantiene la proporción de las dos etiquetas en ambos grupos.

### 4. Entrenar y evaluar

El preprocesamiento y `KNeighborsClassifier` se agrupan en un `Pipeline`.
El clasificador utiliza tres vecinos (`n_neighbors=3`) y pondera más los
vecinos cercanos (`weights="distance"`). Se comparan las etiquetas previstas
con las reales mediante `accuracy_score`.

Después de calcular la exactitud con el conjunto de prueba, el modelo se
entrena nuevamente con todo el catálogo para usar la información de todos los
productos al recomendar.

### 5. Recomendar productos similares

`recommend_product(id_producto, cantidad=3)` busca los vecinos más cercanos
del producto indicado y devuelve nombre, categoría, precio y descuento. El
producto consultado se excluye de los resultados. La función informa con un
error claro si el ID no existe o si la cantidad es menor que uno.

## Instalación y ejecución

Abre PowerShell o una terminal en la carpeta del proyecto y ejecuta:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install pandas scikit-learn
python recommendation_system.py
```

En Linux o macOS, la activación del entorno virtual es:

```bash
source .venv/bin/activate
```

La ejecución muestra la exactitud en los datos de prueba y tres productos
similares a `Audífonos`. Para probar la función con otro ID:

```powershell
python -c "from recommendation_system import recommend_product; print(recommend_product(17, cantidad=2))"
```

Los IDs disponibles son del 1 al 24.

## Salida de ejemplo

La exactitud puede variar si cambian los datos, el modelo o la partición. Con
el conjunto incluido y `random_state=42`, la ejecución observada fue:

```text
Exactitud del modelo en los datos de prueba: 100.00%

Productos similares a 'Audífonos':
                         nombre    categoria  precio  descuento
id_producto
4            Parlante Bluetooth  Electrónica   39990         25
3                       Teclado  Electrónica   24990         20
10               Set de sábanas        Hogar   32990         25
```

Este resultado de prueba es ilustrativo: el catálogo es pequeño y sus etiquetas
se inventaron para el ejercicio, por lo que un porcentaje alto no demuestra
que el sistema sea preciso para usuarios reales.

## Capturas de pantalla para la evidencia

Para documentar visualmente el proceso antes de la entrega:

1. Captura el editor con `recommendation_system.py` abierto y visible.
2. Captura la terminal después de ejecutar `python recommendation_system.py`,
   procurando que se vean la exactitud y la tabla de recomendaciones.
3. Guarda las imágenes dentro de una carpeta `capturas/` en la raíz y enlázalas
   aquí con Markdown, por ejemplo:

   ```markdown
   ![Ejecución del programa](capturas/ejecucion.png)
   ```

Las capturas deben ser imágenes reales de la ejecución local; no se deben
confundir con la salida de ejemplo escrita en este documento.

## Publicar y compartir el repositorio

El repositorio remoto configurado para este proyecto es:

<https://github.com/claudioneira2025/AI_Project>

Para agregar los archivos del proyecto, crear un commit y subirlo a la rama
actual, usa:

```bash
git add README.md recommendation_system.py enlace_repositorio.txt
git commit -m "Documenta sistema de recomendacion de productos"
git push -u origin main
```

No agregues el entorno virtual `.venv`; contiene dependencias instaladas
localmente y está excluido por `.gitignore`. El archivo `enlace_repositorio.txt`
contiene el enlace para entregarlo al docente en el AAI, según las indicaciones
de la actividad.
