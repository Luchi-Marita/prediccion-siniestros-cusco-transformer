"""
Módulo de Operaciones Matriciales y Matemáticas en Python Puro
Proyecto: Predicción de Siniestros Viales y Puntos Críticos en Cusco (SIS070 - IA - UAC)
Autor: Cátedra de Inteligencia Artificial - EPIS UAC

RESTRICCIÓN CRÍTICA:
Prohibido el uso de NumPy, PyTorch, TensorFlow o Pandas.
Todas las operaciones se implementan mediante listas anidadas y la biblioteca estándar math.
"""

import math
from typing import List, Tuple, Optional

# Definición de tipos para matrices y vectores en Python puro
Vector = List[float]
Matrix = List[List[float]]


# ============================================================================
# 1. CREACIÓN Y MANIPULACIÓN BÁSICA DE MATRICES
# ============================================================================

def crear_matriz(filas: int, columnas: int, valor_inicial: float = 0.0) -> Matrix:
    """Crea una matriz de dimensiones (filas x columnas) con un valor constante."""
    return [[valor_inicial for _ in range(columnas)] for _ in range(filas)]


def dimensiones(A: Matrix) -> Tuple[int, int]:
    """Retorna la tupla (filas, columnas) de una matriz."""
    filas = len(A)
    columnas = len(A[0]) if filas > 0 else 0
    return filas, columnas


def transponer(A: Matrix) -> Matrix:
    """
    Calcula la transpuesta de una matriz A: (A^T)_{ij} = A_{ji}.
    Dimensiones resultantes: (columnas x filas).
    """
    filas, columnas = dimensiones(A)
    return [[A[i][j] for i in range(filas)] for j in range(columnas)]


def copiar_matriz(A: Matrix) -> Matrix:
    """Realiza una copia profunda (deep copy) de una matriz."""
    return [[elem for elem in fila] for fila in A]


# ============================================================================
# 2. OPERACIONES ALGEBRAICAS MATRICIALES
# ============================================================================

def suma_matrices(A: Matrix, B: Matrix) -> Matrix:
    """
    Suma elemento a elemento dos matrices: C_{ij} = A_{ij} + B_{ij}.
    Requiere que A y B tengan dimensiones idénticas.
    """
    f_a, c_a = dimensiones(A)
    f_b, c_b = dimensiones(B)
    if f_a != f_b or c_a != c_b:
        raise ValueError(f"Incompatibilidad de dimensiones en suma: ({f_a}x{c_a}) vs ({f_b}x{c_b})")
    
    return [[A[i][j] + B[i][j] for j in range(c_a)] for i in range(f_a)]


def restar_matrices(A: Matrix, B: Matrix) -> Matrix:
    """Resta elemento a elemento dos matrices: C_{ij} = A_{ij} - B_{ij}."""
    f_a, c_a = dimensiones(A)
    f_b, c_b = dimensiones(B)
    if f_a != f_b or c_a != c_b:
        raise ValueError(f"Incompatibilidad de dimensiones en resta: ({f_a}x{c_a}) vs ({f_b}x{c_b})")
    
    return [[A[i][j] - B[i][j] for j in range(c_a)] for i in range(f_a)]


def multiplicacion_escalar(A: Matrix, escalar: float) -> Matrix:
    """Multiplica cada elemento de una matriz por un escalar alpha: C_{ij} = alpha * A_{ij}."""
    filas, columnas = dimensiones(A)
    return [[A[i][j] * escalar for j in range(columnas)] for i in range(filas)]


def multiplicar_matrices(A: Matrix, B: Matrix) -> Matrix:
    """
    Multiplicación matricial clásica: C = A @ B.
    Donde C_{ij} = sum_{k=0}^{K-1} (A_{ik} * B_{kj}).
    Dimensiones: A (M x K), B (K x N) -> C (M x N).
    """
    f_a, c_a = dimensiones(A)
    f_b, c_b = dimensiones(B)
    
    if c_a != f_b:
        raise ValueError(
            f"Dimensiones incompatibles para multiplicación: ({f_a}x{c_a}) @ ({f_b}x{c_b})"
        )
    
    # Transponemos B para optimizar el acceso contiguo por filas en memoria de Python
    B_T = transponer(B)
    
    resultado = crear_matriz(f_a, c_b, 0.0)
    for i in range(f_a):
        fila_A = A[i]
        for j in range(c_b):
            fila_B_T = B_T[j]
            # Producto punto entre fila_A y columna_j de B
            suma = 0.0
            for k in range(c_a):
                suma += fila_A[k] * fila_B_T[k]
            resultado[i][j] = suma
            
    return resultado


def sumar_sesgo(A: Matrix, b: Vector) -> Matrix:
    """
    Añade un vector de sesgo (bias) a cada fila de la matriz A (Broadcasting manual).
    A: (M x N), b: (N) -> C_{ij} = A_{ij} + b_j.
    """
    filas, columnas = dimensiones(A)
    if len(b) != columnas:
        raise ValueError(f"Dimensión de sesgo {len(b)} incompatible con columnas {columnas}")
    
    return [[A[i][j] + b[j] for j in range(columnas)] for i in range(filas)]


# ============================================================================
# 3. FUNCIONES DE ACTIVACIÓN Y NORMALIZACIÓN
# ============================================================================

def relu(x: float) -> float:
    """Función de activación Rectified Linear Unit: max(0, x)."""
    return x if x > 0.0 else 0.0


def matriz_relu(A: Matrix) -> Matrix:
    """Aplica ReLU elemento a elemento en la matriz A."""
    filas, columnas = dimensiones(A)
    return [[relu(A[i][j]) for j in range(columnas)] for i in range(filas)]


def sigmoide(x: float) -> float:
    """
    Función de activación sigmoide numérica estable:
    sigma(x) = 1 / (1 + exp(-x)).
    Previene desbordamiento exponencial clampando x en [-50, 50].
    """
    if x < -50.0:
        return 0.0
    if x > 50.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def softmax_vector(v: Vector, mascara: Optional[List[bool]] = None) -> Vector:
    """
    Softmax con estabilización numérica (sustracción del máximo):
    softmax(z_i) = exp(z_i - max(z)) / sum_j exp(z_j - max(z))
    Soporta máscara booleana: si mascara[i] es True, ese valor se excluye (se asigna -inf).
    """
    if not v:
        return []
    
    # Aplicar máscara si está presente
    valores = []
    for i, x in enumerate(v):
        if mascara is not None and mascara[i]:
            valores.append(-1e9)  # Representación finita de -infinito
        else:
            valores.append(x)
            
    # Sustracción del valor máximo para evitar overflow en exp
    max_val = max(valores)
    exps = [math.exp(x - max_val) if x > -1e8 else 0.0 for x in valores]
    suma_exps = sum(exps)
    
    if suma_exps == 0.0:
        # Distribución uniforme si todos los elementos están enmascarados
        n = len(v)
        return [1.0 / n for _ in range(n)]
        
    return [e / suma_exps for e in exps]


def softmax_matriz(A: Matrix, mascara: Optional[List[List[bool]]] = None) -> Matrix:
    """Aplica softmax por fila a una matriz A."""
    filas, _ = dimensiones(A)
    resultado = []
    for i in range(filas):
        masc_fila = mascara[i] if mascara is not None else None
        resultado.append(softmax_vector(A[i], masc_fila))
    return resultado


def layer_norm(
    A: Matrix, 
    gamma: Vector, 
    beta: Vector, 
    eps: float = 1e-5
) -> Matrix:
    """
    Normalización por Capa (Layer Normalization):
    mu = (1/d) * sum_{j=1}^d x_j
    sigma^2 = (1/d) * sum_{j=1}^d (x_j - mu)^2
    LN(x)_j = ((x_j - mu) / sqrt(sigma^2 + eps)) * gamma_j + beta_j
    
    Calculada a lo largo del eje de características (filas individuales).
    """
    filas, d_model = dimensiones(A)
    if len(gamma) != d_model or len(beta) != d_model:
        raise ValueError("Longitud de gamma/beta debe coincidir con d_model")
        
    resultado = crear_matriz(filas, d_model, 0.0)
    for i in range(filas):
        fila = A[i]
        # Media de la fila
        media = sum(fila) / d_model
        # Varianza de la fila
        varianza = sum((x - media) ** 2 for x in fila) / d_model
        desv_std = math.sqrt(varianza + eps)
        
        # Normalización y reescalamiento afín
        for j in range(d_model):
            norm = (fila[j] - media) / desv_std
            resultado[i][j] = norm * gamma[j] + beta[j]
            
    return resultado


# ============================================================================
# 4. CODIFICACIÓN POSICIONAL SINUSOIDAL (VASWANI ET AL., 2017)
# ============================================================================

def generar_posicion_encoding(seq_len: int, d_model: int) -> Matrix:
    """
    Genera la matriz de Codificación Posicional Sinusoidal de Vaswani et al.:
    PE(pos, 2i)   = sin(pos / (10000^(2i / d_model)))
    PE(pos, 2i+1) = cos(pos / (10000^(2i / d_model)))
    
    Dimensiones resultantes: (seq_len x d_model).
    """
    pe = crear_matriz(seq_len, d_model, 0.0)
    for pos in range(seq_len):
        for i in range(0, d_model, 2):
            denominador = math.pow(10000.0, (2 * i) / float(d_model))
            pe[pos][i] = math.sin(pos / denominador)
            if i + 1 < d_model:
                pe[pos][i + 1] = math.cos(pos / denominador)
    return pe


# ============================================================================
# 5. MÁSCARAS DE ATENCIÓN CAUSAL (LOOK-AHEAD MASK)
# ============================================================================

def crear_mascara_causal(seq_len: int) -> List[List[bool]]:
    """
    Crea la máscara triangular causal para el Decoder.
    Retorna True en posiciones que DEBEN bloquearse (posiciones futuras j > i).
    
    Ejemplo para seq_len=3:
    [[False, True,  True ],
     [False, False, True ],
     [False, False, False]]
    """
    mascara = [[False for _ in range(seq_len)] for _ in range(seq_len)]
    for i in range(seq_len):
        for j in range(seq_len):
            if j > i:
                mascara[i][j] = True
    return mascara


# ============================================================================
# 6. INICIALIZADOR DETERMINISTA DE PESOS (REPRODUCIBILIDAD)
# ============================================================================

class GeneradorAleatorioLCG:
    """
    Generador Congruencial Lineal (LCG) puro para inicialización determinista de pesos.
    Garantiza reproducibilidad absoluta en cualquier plataforma sin dependencias externas.
    Formula: X_{n+1} = (a * X_n + c) % m
    Parámetros de Knuth: a = 6364136223846793005, c = 1442695040888963407, m = 2^64
    """
    def __init__(self, semilla: int = 42):
        self.estado = semilla & 0xFFFFFFFFFFFFFFFF
        self.a = 6364136223846793005
        self.c = 1442695040888963407
        self.m = 2**64

    def siguiente_flotante(self) -> float:
        """Retorna un número pseudoaleatorio en el rango [0.0, 1.0)."""
        self.estado = (self.a * self.estado + self.c) % self.m
        return (self.estado >> 11) / float(1 << 53)

    def uniforme(self, minimo: float, maximo: float) -> float:
        """Retorna un valor en [minimo, maximo)."""
        return minimo + (maximo - minimo) * self.siguiente_flotante()

    def normal_box_muller(self, media: float = 0.0, desv_std: float = 1.0) -> float:
        """Genera números con distribución normal N(mu, sigma) usando la transformada Box-Muller."""
        u1 = max(1e-12, self.siguiente_flotante())
        u2 = self.siguiente_flotante()
        z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return media + desv_std * z0


def inicializar_xavier(filas: int, columnas: int, lcg: GeneradorAleatorioLCG) -> Matrix:
    """
    Inicialización Xavier/Glorot Normal para capas densas:
    sigma = sqrt(2 / (fan_in + fan_out))
    """
    limite = math.sqrt(2.0 / float(filas + columnas))
    return [[lcg.normal_box_muller(0.0, limite) for _ in range(columnas)] for _ in range(filas)]
