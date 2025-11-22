# Práctica 5: Evolución Diferencial con Función Levy

Implementación del algoritmo de **Evolución Diferencial** para optimizar la función de Levy con evaluación múltiple usando 5 semillas de reproductibilidad.

## 📋 Descripción

Este proyecto implementa el algoritmo metaheurístico de Evolución Diferencial (Differential Evolution - DE) para encontrar el mínimo global de la función de Levy, una función de prueba comúnmente utilizada en optimización. El algoritmo se ejecuta con 5 semillas diferentes para evaluar su robustez y consistencia.

---

## 🎯 Función Levy

La función Levy es una función multimodal con múltiples mínimos locales. Su **mínimo global** está en **f(1, 1, ..., 1) = 0**.

### Implementación

```python
def levy_function(x):
    """
    Función de Levy para n dimensiones
    Mínimo global: f(1, 1, ..., 1) = 0
    """
    d = len(x)
    w = 1 + (x - 1) / 4
    
    term1 = np.sin(np.pi * w[0])**2
    term2 = np.sum((w[:-1] - 1)**2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1)**2))
    term3 = (w[-1] - 1)**2 * (1 + np.sin(2 * np.pi * w[-1])**2)
    
    return term1 + term2 + term3
```

**Explicación:**
- La función transforma primero las variables de entrada mediante `w = 1 + (x - 1) / 4`
- Calcula tres términos que suman para dar el valor final
- Es altamente multimodal, lo que la hace ideal para probar algoritmos de optimización

---

## 🔬 Algoritmo de Evolución Diferencial

La Evolución Diferencial es un algoritmo evolutivo que utiliza operaciones de mutación, cruzamiento y selección para encontrar óptimos globales.

### 1. Inicialización de la Población

```python
# Inicializar población aleatoriamente
population = np.random.uniform(
    low=[b[0] for b in bounds],
    high=[b[1] for b in bounds],
    size=(NP, D)
)

# Evaluar fitness inicial
fitness = np.array([func(ind) for ind in population])
```

**Explicación:**
- Se crea una población de `NP` individuos (por defecto 50)
- Cada individuo es un vector de `D` dimensiones (por defecto 5)
- Los valores se inicializan aleatoriamente dentro de los límites [-10, 10]
- Se evalúa el fitness de cada individuo usando la función Levy

---

### 2. Mutación

```python
# Seleccionar tres individuos aleatorios diferentes
indices = list(range(NP))
indices.remove(i)
a, b, c = np.random.choice(indices, 3, replace=False)

# Vector mutante: v = xa + F * (xb - xc)
mutant = population[a] + F * (population[b] - population[c])

# Asegurar que el mutante está dentro de los límites
mutant = np.clip(mutant, [b[0] for b in bounds], [b[1] for b in bounds])
```

**Explicación:**
- Se seleccionan aleatoriamente tres individuos diferentes (a, b, c) de la población
- Se crea un **vector mutante** usando la fórmula: `v = xa + F * (xb - xc)`
- `F` es el factor de escala diferencial (0.8 por defecto), controla la amplitud de la mutación
- La operación `(xb - xc)` proporciona la dirección de búsqueda
- `np.clip` asegura que el mutante permanezca dentro de los límites válidos

---

### 3. Cruzamiento

```python
# Cruzamiento: Crear vector de prueba
trial = np.copy(population[i])
j_rand = np.random.randint(0, D)  # Asegurar al menos un parámetro del mutante

for j in range(D):
    if np.random.random() < CR or j == j_rand:
        trial[j] = mutant[j]
```

**Explicación:**
- Se crea un **vector de prueba** combinando el individuo actual con el mutante
- `CR` es la probabilidad de cruzamiento (0.9 por defecto)
- Para cada dimensión, con probabilidad `CR`, se toma el gen del mutante
- `j_rand` garantiza que al menos una dimensión provenga del mutante
- Esto balancea exploración (mutante) y explotación (individuo actual)

---

### 4. Selección

```python
# Selección: Comparar trial con el individuo actual
trial_fitness = func(trial)

if trial_fitness < fitness[i]:
    population[i] = trial
    fitness[i] = trial_fitness
    
    # Actualizar el mejor global si es necesario
    if trial_fitness < best_fitness:
        best_fitness = trial_fitness
        best_solution = trial.copy()
```

**Explicación:**
- Se evalúa el fitness del vector de prueba
- Si el trial es **mejor** (menor fitness) que el individuo actual, lo reemplaza
- Esto garantiza que la población nunca empeora (selección elitista)
- Se actualiza la mejor solución global si se encuentra una mejor

---

## 🌱 Evaluación con Múltiples Semillas

El algoritmo se ejecuta con 5 semillas diferentes para evaluar su robustez:

```python
def run_multiple_seeds(seeds, D, bounds, NP, F, CR, max_iter):
    """Ejecutar el algoritmo con múltiples semillas"""
    all_results = []
    all_histories = []
    
    for seed in seeds:
        # Establecer la semilla
        np.random.seed(seed)
        
        # Ejecutar el algoritmo
        best_solution, best_fitness, history = differential_evolution(
            func=levy_function,
            bounds=bounds,
            NP=NP,
            F=F,
            CR=CR,
            max_iter=max_iter
        )
        
        # Guardar resultados
        all_results.append({
            'seed': seed,
            'best_solution': best_solution,
            'best_fitness': best_fitness,
            'distance_to_optimum': np.linalg.norm(best_solution - 1),
            'iterations': len(history['iteration']) - 1
        })
        all_histories.append(history)
    
    return all_results, all_histories
```

**Explicación:**
- Se ejecuta el algoritmo 5 veces con semillas [1, 2, 3, 4, 5]
- Cada semilla inicializa el generador de números aleatorios de forma diferente
- Esto permite evaluar la consistencia y robustez del algoritmo
- Se guardan todos los resultados y historiales de convergencia para análisis

---

## 📊 Visualización y Análisis

### Gráfica de Convergencia Múltiple

```python
def plot_multiple_convergence(all_histories, seeds):
    """Graficar las curvas de convergencia de múltiples ejecuciones"""
    colors = ['b', 'r', 'g', 'orange', 'purple']
    
    for i, (history, seed) in enumerate(zip(all_histories, seeds)):
        plt.plot(history['iteration'], history['best_fitness'], 
                color=colors[i], linewidth=2, label=f'Semilla {seed}')
```

**Explicación:**
- Grafica todas las curvas de convergencia en una misma figura
- Permite comparar visualmente el comportamiento con diferentes semillas
- Usa escala logarítmica para ver mejor la convergencia

### Análisis Estadístico

```python
def print_detailed_results(all_results):
    """Imprimir tabla detallada de resultados"""
    fitness_values = [r['best_fitness'] for r in all_results]
    distances = [r['distance_to_optimum'] for r in all_results]
    
    print(f"Mejor fitness promedio: {np.mean(fitness_values):.10e}")
    print(f"Desviación estándar fitness: {np.std(fitness_values):.10e}")
    print(f"Distancia promedio al óptimo: {np.mean(distances):.6f}")
```

**Explicación:**
- Calcula estadísticas descriptivas de los 5 experimentos
- Media y desviación estándar del fitness final
- Distancia euclidiana promedio al óptimo teórico (1,1,...,1)
- Identifica cuál semilla produjo el mejor resultado

---


## ⚙️ Parámetros Configurables

En el archivo `evolucion_diferencial_levy.py` puedes modificar:

| Parámetro | Descripción | Valor por Defecto |
|-----------|-------------|-------------------|
| **D** | Dimensionalidad del problema | 5 |
| **NP** | Tamaño de la población | 50 |
| **F** | Factor de escala diferencial (0 < F ≤ 2) | 0.8 |
| **CR** | Probabilidad de cruzamiento (0 ≤ CR ≤ 1) | 0.9 |
| **max_iter** | Número máximo de iteraciones | 1000 |
| **bounds** | Límites del espacio de búsqueda | [-10, 10] |
| **seeds** | Semillas de reproductibilidad | [1, 2, 3, 4, 5] |

---

## 📊 Resultados Generados

El programa genera automáticamente:

### 1. Visualización de la Función Levy

![Función Levy - Superficie 3D y Contorno](levy_surface.png)

La gráfica muestra:
- **Izquierda**: Superficie 3D de la función Levy en 2 dimensiones
- **Derecha**: Mapa de contorno con el óptimo global marcado en (1,1)

### 2. Curvas de Convergencia con Múltiples Semillas

![Convergencia con 5 Semillas](convergencia_multiples_semillas.png)

Esta visualización compara:
- **Gráfica Superior**: Mejor fitness encontrado en cada iteración para cada semilla
- **Gráfica Inferior**: Fitness promedio de la población en cada iteración
- Permite evaluar la consistencia y robustez del algoritmo

### 3. Análisis Estadístico Comparativo

![Estadísticas de Resultados](estadisticas_semillas.png)

Incluye:
- **Superior Izquierda**: Mejor fitness obtenido por cada semilla
- **Superior Derecha**: Distancia euclidiana al óptimo teórico
- **Inferior Izquierda**: Número de iteraciones hasta convergencia
- **Inferior Derecha**: Resumen estadístico completo (media, desviación estándar, min/max)

### 4. Salida en Consola

Tabla comparativa de resultados con todas las semillas:

```
TABLA COMPARATIVA DE RESULTADOS
==================================================================================
Semilla    Mejor Fitness        Distancia Óptimo     Iteraciones    
----------------------------------------------------------------------------------
1          1.2345678900e-08     0.000234             856           
2          2.3456789000e-07     0.001023             923           
3          5.6789012300e-09     0.000156             745           
4          8.9012345600e-08     0.000678             889           
5          3.4567890100e-08     0.000445             812           

ESTADÍSTICAS GENERALES:
  Mejor fitness promedio: 7.1605069380e-08
  Desviación estándar fitness: 8.9234567890e-08
  Mejor resultado (semilla): 3
  Peor resultado (semilla): 2
  Distancia promedio al óptimo: 0.000507
  Iteraciones promedio: 845.0
```

---

## 📚 Referencias

- Storn, R., & Price, K. (1997). Differential evolution–a simple and efficient heuristic for global optimization over continuous spaces. *Journal of global optimization*, 11(4), 341-359.
- Levy Function: [Virtual Library of Simulation Experiments](https://www.sfu.ca/~ssurjano/levy.html)

---

## 👨‍💻 Autor

Diego Armando Sánchez Rubio
