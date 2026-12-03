import numpy as np
import pandas as pd


class RegresionLineal:
  """Modelo de regresión lineal resuelto mediante ecuaciones normales,

  implementado siguiendo la interfaz estándar de scikit-learn.

  Parámetros:
  -----------
  fit_intercept : bool, por defecto True
      Si es True, calcula el término independiente (b0).
      Si es False, ajusta el modelo pasando por el origen.

  Atributos tras entrenar (.fit):
  --------------------------------
  intercept_ : float
      Término independiente (b0). Vale 0.0 si fit_intercept=False.
  coef_ : np.ndarray de forma (n_variables,)
      Pesos estimados para cada variable predictora.
  feature_names_in_ : list[str]
      Nombres de las columnas vistas durante el entrenamiento.
  """

  def __init__(self, fit_intercept: bool = True):
    # Guardamos los hiperparámetros de configuración
    self.fit_intercept = fit_intercept

    # Inicializamos los atributos que aprenderá el modelo (convención con '_' final)
    self.intercept_: float | None = None
    self.coef_: np.ndarray | None = None
    self.feature_names_in_: list[str] | None = None

  def _preparar_X(
      self, X: pd.DataFrame | pd.Series | np.ndarray, guardar_nombres: bool = False
  ) -> np.ndarray:
    """Método interno auxiliar para validar dimensiones y extraer metadatos."""
    if isinstance(X, pd.DataFrame):
      if guardar_nombres:
        self.feature_names_in_ = list(X.columns)
      X_arr = X.to_numpy(dtype=float)
    elif isinstance(X, pd.Series):
      if guardar_nombres:
        self.feature_names_in_ = [X.name if X.name is not None else "x_1"]
      X_arr = X.to_numpy(dtype=float).reshape(-1, 1)
    else:
      X_arr = np.asarray(X, dtype=float)
      if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
      if guardar_nombres:
        self.feature_names_in_ = [
            f"x_{i}" for i in range(1, X_arr.shape[1] + 1)
        ]

    return X_arr

  def fit(
      self,
      X: pd.DataFrame | pd.Series | np.ndarray,
      y: pd.Series | pd.DataFrame | np.ndarray,
  ) -> "RegresionLineal":
    """Entrena el modelo resolviendo el sistema (A^T * A) * beta = A^T * y."""
    X_arr = self._preparar_X(X, guardar_nombres=True)

    if isinstance(y, (pd.DataFrame, pd.Series)):
      y_arr = y.to_numpy(dtype=float).ravel()
    else:
      y_arr = np.asarray(y, dtype=float).ravel()

    # 1. Construir la matriz de diseño A
    if self.fit_intercept:
      n_muestras = X_arr.shape[0]
      A = np.hstack((np.ones((n_muestras, 1)), X_arr))
    else:
      A = X_arr

    # 2. Resolver las ecuaciones normales
    A_T = A.T
    beta = np.linalg.solve(A_T @ A, A_T @ y_arr)

    # 3. Separar y almacenar los parámetros aprendidos (como hace scikit-learn)
    if self.fit_intercept:
      self.intercept_ = float(beta[0])
      self.coef_ = beta[1:]
    else:
      self.intercept_ = 0.0
      self.coef_ = beta

    # Devolver self permite encadenar llamadas: modelo.fit(X, y).predict(X_test)
    return self

  def predict(self, X: pd.DataFrame | pd.Series | np.ndarray) -> np.ndarray:
    """Realiza predicciones sobre nuevos datos usando los pesos almacenados."""
    if self.coef_ is None or self.intercept_ is None:
      raise RuntimeError(
          "El modelo no está entrenado. Llama primero a .fit(X, y)."
      )

    X_arr = self._preparar_X(X, guardar_nombres=False)

    if X_arr.shape[1] != len(self.coef_):
      raise ValueError(
          f"Se esperaban {len(self.coef_)} variables, pero se recibieron"
          f" {X_arr.shape[1]}."
      )

    # Producto matricial directo: y_hat = X * coef_ + intercept_
    return X_arr @ self.coef_ + self.intercept_

  def imprimir_coeficientes(self) -> None:
    """Muestra por pantalla los parámetros aprendidos con los nombres de las variables."""
    if self.coef_ is None or self.feature_names_in_ is None:
      raise RuntimeError(
          "El modelo no está entrenado. Llama primero a .fit(X, y)."
      )

    if self.fit_intercept:
      print(f"Término independiente (b0): {self.intercept_:.4f}")
    else:
      print("Modelo sin término independiente (pasa por el origen):")

    for i, (nombre, coef) in enumerate(
        zip(self.feature_names_in_, self.coef_), start=1
    ):
      print(f"Coeficiente '{nombre}' (b{i}): {coef:.4f}")