import numpy as np
import pandas as pd


def regresion_lineal(
    X: pd.DataFrame | pd.Series | np.ndarray,
    y: pd.Series | pd.DataFrame | np.ndarray,
    b0: bool = True,
) -> np.ndarray:
  """Calcula los coeficientes de un modelo de regresión lineal mediante método matricial.

  Parámetros:
  -----------
  X : pd.DataFrame, pd.Series o array-like de forma (n_muestras, n_variables)
      Variables predictoras.
  y : pd.Series, pd.DataFrame (1 columna) o array-like de forma (n_muestras,)
      Variable objetivo (imágenes).
  b0 : bool, por defecto True
      Si es True, incluye el término independiente (intercepto) añadiendo una
      columna de unos. Si es False, ajusta el modelo pasando por el origen.

  Retorna:
  --------
  beta : np.ndarray
      - Si b0=True:  [b_0 (independiente), b_1, b_2, ..., b_n]
      - Si b0=False: [b_1, b_2, ..., b_n]
  """
  # Extraer arrays de NumPy si las entradas vienen de Pandas
  if isinstance(X, (pd.DataFrame, pd.Series)):
    X = X.to_numpy(dtype=float)
  else:
    X = np.asarray(X, dtype=float)

  if isinstance(y, (pd.DataFrame, pd.Series)):
    y = y.to_numpy(dtype=float).ravel()
  else:
    y = np.asarray(y, dtype=float).ravel()

  # Si X es 1D, convertir a matriz columna (n, 1)
  if X.ndim == 1:
    X = X.reshape(-1, 1)

  # 1. Construir la matriz A según el valor de b0
  if b0:
    n_muestras = X.shape[0]
    columna_unos = np.ones((n_muestras, 1))
    A = np.hstack((columna_unos, X))
  else:
    A = X

  # 2. Calcular A traspuesta y el producto matricial (A^T * A)
  A_T = A.T
  ATA = A_T @ A

  # 3. Calcular el vector (A^T * y)
  ATy = A_T @ y

  # 4. Resolver el sistema (A^T * A) * beta = A^T * y
  beta = np.linalg.solve(ATA, ATy)

  return beta


def coeficientes(
    coeficientes: np.ndarray, X: pd.DataFrame | pd.Series | np.ndarray
) -> None:
  """Imprime los coeficientes detectando si existe término independiente (b0)

  y mostrando los nombres reales de las variables si X proviene de Pandas.
  """
  # 1. Calcular el número de columnas y obtener los nombres de las variables
  if isinstance(X, pd.DataFrame):
    num_columnas = X.shape[1]
    nombres_vars = list(X.columns)
  elif isinstance(X, pd.Series):
    num_columnas = 1
    # Si la Serie tiene nombre lo usamos; si no, usamos 'x_1'
    nombres_vars = [X.name if X.name is not None else "x_1"]
  else:
    # Respaldo por si X es un array de NumPy
    num_columnas = 1 if X.ndim == 1 else X.shape[1]
    nombres_vars = [f"x_{i}" for i in range(1, num_columnas + 1)]

  # 2. Calcular la longitud de los coeficientes
  num_coeficientes = len(coeficientes)

  # 3. Condicional para determinar si se incluyó b0 e imprimir con nombres reales
  if num_coeficientes == num_columnas + 1:
    print(f"Término independiente (b0): {coeficientes[0]:.4f}")
    for i, (nombre, coef) in enumerate(
        zip(nombres_vars, coeficientes[1:]), start=1
    ):
      print(f"Coeficiente '{nombre}' (b{i}): {coef:.4f}")
  else:
    print("Modelo sin término independiente (pasa por el origen):")
    for i, (nombre, coef) in enumerate(
        zip(nombres_vars, coeficientes), start=1
    ):
      print(f"Coeficiente '{nombre}' (b{i}): {coef:.4f}")