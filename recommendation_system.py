"""
Sistema sencillo de recomendación de productos con datos de ejemplo.

Dependencias:
    pip install pandas scikit-learn
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Cada fila representa un producto. La columna "recomendado" es una etiqueta
# ficticia (0 = no destacado, 1 = destacado) para poder entrenar y evaluar
# el clasificador con este conjunto de ejemplo.
productos = pd.DataFrame(
    [
        (1, "Audífonos", "Electrónica", 29990, 30, 1),
        (2, "Mouse inalámbrico", "Electrónica", 12990, 25, 1),
        (3, "Teclado", "Electrónica", 24990, 20, 1),
        (4, "Parlante Bluetooth", "Electrónica", 39990, 25, 1),
        (5, "Cargador USB", "Electrónica", 9990, 5, 0),
        (6, "Cable HDMI", "Electrónica", 7990, 0, 0),
        (7, "Webcam", "Electrónica", 34990, 10, 0),
        (8, "Memoria USB", "Electrónica", 11990, 5, 0),
        (9, "Lámpara de escritorio", "Hogar", 19990, 30, 1),
        (10, "Set de sábanas", "Hogar", 32990, 25, 1),
        (11, "Organizador", "Hogar", 14990, 20, 1),
        (12, "Almohada", "Hogar", 17990, 25, 1),
        (13, "Taza de cerámica", "Hogar", 5990, 5, 0),
        (14, "Percha", "Hogar", 3990, 0, 0),
        (15, "Cojín", "Hogar", 9990, 10, 0),
        (16, "Vaso", "Hogar", 2990, 5, 0),
        (17, "Mochila deportiva", "Deportes", 35990, 30, 1),
        (18, "Mat de yoga", "Deportes", 21990, 25, 1),
        (19, "Botella reutilizable", "Deportes", 12990, 20, 1),
        (20, "Guantes de entrenamiento", "Deportes", 15990, 25, 1),
        (21, "Cuerda para saltar", "Deportes", 8990, 5, 0),
        (22, "Pelota", "Deportes", 10990, 0, 0),
        (23, "Toalla deportiva", "Deportes", 7990, 10, 0),
        (24, "Banda elástica", "Deportes", 6990, 5, 0),
    ],
    columns=[
        "id_producto",
        "nombre",
        "categoria",
        "precio",
        "descuento",
        "recomendado",
    ],
).set_index("id_producto")

CARACTERISTICAS = ["categoria", "precio", "descuento"]
X = productos[CARACTERISTICAS]
y = productos["recomendado"]

# Separamos los datos antes de entrenar para evaluar el modelo con ejemplos
# que no utilizó durante su primera etapa de entrenamiento.
X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y,
)

# La categoría es texto y se transforma en columnas numéricas. El precio y
# el descuento se estandarizan para que sus escalas no dominen las distancias.
preprocesador = ColumnTransformer(
    transformers=[
        ("categoria", OneHotEncoder(handle_unknown="ignore"), ["categoria"]),
        ("numericas", StandardScaler(), ["precio", "descuento"]),
    ]
)

modelo = Pipeline(
    steps=[
        ("preprocesador", preprocesador),
        ("clasificador", KNeighborsClassifier(n_neighbors=3, weights="distance")),
    ]
)

# Entrenamos y medimos la exactitud antes de usar todos los datos disponibles.
modelo.fit(X_entrenamiento, y_entrenamiento)
predicciones = modelo.predict(X_prueba)
exactitud = accuracy_score(y_prueba, predicciones)

# Una vez calculada la evaluación, entrenamos con todo el catálogo para que
# la función de recomendaciones pueda buscar entre todos los productos.
modelo.fit(X, y)


def recommend_product(id_producto, cantidad=3):
    """Devuelve productos similares al producto indicado por su ID."""
    if id_producto not in productos.index:
        raise ValueError(f"No existe un producto con ID {id_producto}.")
    if cantidad < 1:
        raise ValueError("La cantidad de recomendaciones debe ser al menos 1.")

    # Transformamos el producto con el mismo preprocesador usado por el modelo.
    consulta = productos.loc[[id_producto], CARACTERISTICAS]
    consulta_transformada = modelo.named_steps["preprocesador"].transform(consulta)
    clasificador = modelo.named_steps["clasificador"]

    # Solicitamos un vecino adicional para quitar el producto consultado.
    total_vecinos = min(cantidad + 1, len(productos))
    _, posiciones = clasificador.kneighbors(
        consulta_transformada,
        n_neighbors=total_vecinos,
    )
    ids_vecinos = [
        productos.index[posicion]
        for posicion in posiciones[0]
        if productos.index[posicion] != id_producto
    ][:cantidad]

    return productos.loc[ids_vecinos, ["nombre", "categoria", "precio", "descuento"]]


if __name__ == "__main__":
    print(f"Exactitud del modelo en los datos de prueba: {exactitud:.2%}")
    print("\nProductos similares a 'Audífonos':")
    print(recommend_product(1).to_string())