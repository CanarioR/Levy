import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def levy_function(x):
    d = len(x)
    w = 1 + (x - 1) / 4
    
    term1 = np.sin(np.pi * w[0])**2
    
    term2 = np.sum((w[:-1] - 1)**2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1)**2))
    
    term3 = (w[-1] - 1)**2 * (1 + np.sin(2 * np.pi * w[-1])**2)
    
    return term1 + term2 + term3


def differential_evolution(func, bounds, NP=50, F=0.8, CR=0.9, max_iter=1000, tol=1e-6):
    D = len(bounds)
    
    # Inicializar población aleatoriamente
    population = np.random.uniform(
        low=[b[0] for b in bounds],
        high=[b[1] for b in bounds],
        size=(NP, D)
    )
    
    # Evaluar fitness inicial
    fitness = np.array([func(ind) for ind in population])
    
    # Encontrar el mejor individuo inicial
    best_idx = np.argmin(fitness)
    best_solution = population[best_idx].copy()
    best_fitness = fitness[best_idx]
    
    # Historial para visualización
    history = {
        'best_fitness': [best_fitness],
        'mean_fitness': [np.mean(fitness)],
        'iteration': [0]
    }
    
    print(f"Iteración 0: Mejor fitness = {best_fitness:.6f}")
    
    # Proceso evolutivo
    for iteration in range(1, max_iter + 1):
        for i in range(NP):
            # Mutación: Seleccionar tres individuos aleatorios diferentes
            indices = list(range(NP))
            indices.remove(i)
            a, b, c = np.random.choice(indices, 3, replace=False)
            
            # Vector mutante: v = xa + F * (xb - xc)
            mutant = population[a] + F * (population[b] - population[c])
            
            # Asegurar que el mutante está dentro de los límites
            mutant = np.clip(mutant, [b[0] for b in bounds], [b[1] for b in bounds])
            
            # Cruzamiento: Crear vector de prueba
            trial = np.copy(population[i])
            j_rand = np.random.randint(0, D)  # Asegurar al menos un parámetro del mutante
            
            for j in range(D):
                if np.random.random() < CR or j == j_rand:
                    trial[j] = mutant[j]
            
            # Selección: Comparar trial con el individuo actual
            trial_fitness = func(trial)
            
            if trial_fitness < fitness[i]:
                population[i] = trial
                fitness[i] = trial_fitness
                
                # Actualizar el mejor global si es necesario
                if trial_fitness < best_fitness:
                    best_fitness = trial_fitness
                    best_solution = trial.copy()
        
        # Guardar historial
        history['best_fitness'].append(best_fitness)
        history['mean_fitness'].append(np.mean(fitness))
        history['iteration'].append(iteration)
        
        # Imprimir progreso cada 100 iteraciones
        if iteration % 100 == 0:
            print(f"Iteración {iteration}: Mejor fitness = {best_fitness:.6f}")
        
        # Criterio de parada: convergencia
        if best_fitness < tol:
            print(f"Convergencia alcanzada en iteración {iteration}")
            break
    
    return best_solution, best_fitness, history


def plot_convergence(history):
    plt.figure(figsize=(10, 6))
    plt.plot(history['iteration'], history['best_fitness'], 'b-', label='Mejor fitness', linewidth=2)
    plt.plot(history['iteration'], history['mean_fitness'], 'r--', label='Fitness promedio', linewidth=1.5)
    plt.xlabel('Iteración', fontsize=12)
    plt.ylabel('Valor de fitness', fontsize=12)
    plt.title('Convergencia de Evolución Diferencial en Función Levy', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('convergencia_levy.png', dpi=300)
    plt.show()


def plot_multiple_convergence(all_histories, seeds):
    colors = ['b', 'r', 'g', 'orange', 'purple']
    
    plt.figure(figsize=(14, 8))
    
    # Subplot 1: Todas las curvas juntas
    plt.subplot(2, 1, 1)
    for i, (history, seed) in enumerate(zip(all_histories, seeds)):
        plt.plot(history['iteration'], history['best_fitness'], 
                color=colors[i], linewidth=2, label=f'Semilla {seed}')
    plt.xlabel('Iteración', fontsize=12)
    plt.ylabel('Mejor fitness', fontsize=12)
    plt.title('Comparación de Convergencia con Diferentes Semillas', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10, loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    # Subplot 2: Fitness promedio
    plt.subplot(2, 1, 2)
    for i, (history, seed) in enumerate(zip(all_histories, seeds)):
        plt.plot(history['iteration'], history['mean_fitness'], 
                color=colors[i], linewidth=2, linestyle='--', label=f'Semilla {seed}')
    plt.xlabel('Iteración', fontsize=12)
    plt.ylabel('Fitness promedio', fontsize=12)
    plt.title('Fitness Promedio de la Población', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10, loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    plt.tight_layout()
    plt.savefig('convergencia_multiples_semillas.png', dpi=300)
    plt.show()


def plot_statistics(all_results):
    seeds = [r['seed'] for r in all_results]
    best_fitness = [r['best_fitness'] for r in all_results]
    final_distances = [r['distance_to_optimum'] for r in all_results]
    iterations = [r['iterations'] for r in all_results]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Gráfica 1: Mejor fitness por semilla
    axes[0, 0].bar(range(len(seeds)), best_fitness, color='steelblue', edgecolor='black')
    axes[0, 0].set_xlabel('Semilla', fontsize=11)
    axes[0, 0].set_ylabel('Mejor fitness', fontsize=11)
    axes[0, 0].set_title('Mejor Fitness Obtenido por Semilla', fontsize=12, fontweight='bold')
    axes[0, 0].set_xticks(range(len(seeds)))
    axes[0, 0].set_xticklabels(seeds)
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    axes[0, 0].set_yscale('log')
    
    # Gráfica 2: Distancia al óptimo
    axes[0, 1].bar(range(len(seeds)), final_distances, color='coral', edgecolor='black')
    axes[0, 1].set_xlabel('Semilla', fontsize=11)
    axes[0, 1].set_ylabel('Distancia euclidiana', fontsize=11)
    axes[0, 1].set_title('Distancia al Óptimo (1,1,...,1)', fontsize=12, fontweight='bold')
    axes[0, 1].set_xticks(range(len(seeds)))
    axes[0, 1].set_xticklabels(seeds)
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Gráfica 3: Iteraciones hasta convergencia
    axes[1, 0].bar(range(len(seeds)), iterations, color='lightgreen', edgecolor='black')
    axes[1, 0].set_xlabel('Semilla', fontsize=11)
    axes[1, 0].set_ylabel('Iteraciones', fontsize=11)
    axes[1, 0].set_title('Iteraciones Hasta Convergencia', fontsize=12, fontweight='bold')
    axes[1, 0].set_xticks(range(len(seeds)))
    axes[1, 0].set_xticklabels(seeds)
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Gráfica 4: Resumen estadístico
    axes[1, 1].axis('off')
    stats_text = f"""
    RESUMEN ESTADÍSTICO
    {'='*40}
    
    Mejor fitness:
      - Mínimo: {min(best_fitness):.6e}
      - Máximo: {max(best_fitness):.6e}
      - Promedio: {np.mean(best_fitness):.6e}
      - Desv. Est.: {np.std(best_fitness):.6e}
    
    Distancia al óptimo:
      - Mínimo: {min(final_distances):.6f}
      - Máximo: {max(final_distances):.6f}
      - Promedio: {np.mean(final_distances):.6f}
      - Desv. Est.: {np.std(final_distances):.6f}
    
    Iteraciones:
      - Mínimo: {min(iterations)}
      - Máximo: {max(iterations)}
      - Promedio: {np.mean(iterations):.1f}
    """
    axes[1, 1].text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
                     verticalalignment='center')
    
    plt.tight_layout()
    plt.savefig('estadisticas_semillas.png', dpi=300)
    plt.show()


def plot_levy_surface():
    x = np.linspace(-10, 10, 100)
    y = np.linspace(-10, 10, 100)
    X, Y = np.meshgrid(x, y)
    
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = levy_function(np.array([X[i, j], Y[i, j]]))
    
    fig = plt.figure(figsize=(12, 5))
    
    # Gráfica 3D
    ax1 = fig.add_subplot(121, projection='3d')
    surf = ax1.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, edgecolor='none')
    ax1.set_xlabel('x₁')
    ax1.set_ylabel('x₂')
    ax1.set_zlabel('f(x₁, x₂)')
    ax1.set_title('Función Levy 3D')
    fig.colorbar(surf, ax=ax1, shrink=0.5)
    
    # Gráfica de contorno
    ax2 = fig.add_subplot(122)
    contour = ax2.contourf(X, Y, Z, levels=50, cmap='viridis')
    ax2.contour(X, Y, Z, levels=20, colors='black', alpha=0.3, linewidths=0.5)
    ax2.plot(1, 1, 'r*', markersize=15, label='Óptimo global (1,1)')
    ax2.set_xlabel('x₁')
    ax2.set_ylabel('x₂')
    ax2.set_title('Función Levy - Mapa de contorno')
    ax2.legend()
    fig.colorbar(contour, ax=ax2)
    
    plt.tight_layout()
    plt.savefig('levy_surface.png', dpi=300)
    plt.show()


def run_multiple_seeds(seeds, D, bounds, NP, F, CR, max_iter):
    all_results = []
    all_histories = []
    
    for seed in seeds:
        print(f"\n{'='*70}")
        print(f"EJECUTANDO CON SEMILLA {seed}")
        print(f"{'='*70}")
        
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
        
        # Calcular distancia al óptimo
        distance_to_optimum = np.linalg.norm(best_solution - 1)
        
        # Guardar resultados
        result = {
            'seed': seed,
            'best_solution': best_solution,
            'best_fitness': best_fitness,
            'distance_to_optimum': distance_to_optimum,
            'iterations': len(history['iteration']) - 1
        }
        
        all_results.append(result)
        all_histories.append(history)
        
        # Mostrar resultados de esta semilla
        print(f"\nRESULTADOS CON SEMILLA {seed}:")
        print(f"  Mejor fitness: {best_fitness:.10f}")
        print(f"  Distancia al óptimo: {distance_to_optimum:.6f}")
        print(f"  Iteraciones: {result['iterations']}")
    
    return all_results, all_histories


def print_detailed_results(all_results):
    print("\n" + "="*90)
    print("TABLA COMPARATIVA DE RESULTADOS")
    print("="*90)
    print(f"{'Semilla':<10} {'Mejor Fitness':<20} {'Distancia Óptimo':<20} {'Iteraciones':<15}")
    print("-"*90)
    
    for result in all_results:
        print(f"{result['seed']:<10} {result['best_fitness']:<20.10e} "
              f"{result['distance_to_optimum']:<20.6f} {result['iterations']:<15}")
    
    print("-"*90)
    
    # Estadísticas generales
    fitness_values = [r['best_fitness'] for r in all_results]
    distances = [r['distance_to_optimum'] for r in all_results]
    iterations = [r['iterations'] for r in all_results]
    
    print(f"\nESTADÍSTICAS GENERALES:")
    print(f"  Mejor fitness promedio: {np.mean(fitness_values):.10e}")
    print(f"  Desviación estándar fitness: {np.std(fitness_values):.10e}")
    print(f"  Mejor resultado (semilla): {all_results[np.argmin(fitness_values)]['seed']}")
    print(f"  Peor resultado (semilla): {all_results[np.argmax(fitness_values)]['seed']}")
    print(f"  Distancia promedio al óptimo: {np.mean(distances):.6f}")
    print(f"  Iteraciones promedio: {np.mean(iterations):.1f}")
    print("="*90)


def main():
    print("="*70)
    print("PRÁCTICA 5: EVOLUCIÓN DIFERENCIAL CON FUNCIÓN LEVY")
    print("="*70)
    print()
    
    # Visualizar la función Levy
    print("Generando visualización de la función Levy...")
    plot_levy_surface()
    print()
    
    # Parámetros del problema
    D = 5  # Dimensionalidad (puedes cambiar esto)
    bounds = [(-10, 10)] * D  # Límites para cada dimensión
    
    print(f"Configuración del problema:")
    print(f"  - Dimensiones: {D}")
    print(f"  - Límites: {bounds[0]}")
    print(f"  - Óptimo teórico: f(1, 1, ..., 1) = 0")
    print()
    
    # Parámetros del algoritmo
    NP = 50          # Tamaño de población
    F = 0.8          # Factor de escala
    CR = 0.9         # Probabilidad de cruzamiento
    max_iter = 1000  # Iteraciones máximas
    
    print(f"Parámetros de Evolución Diferencial:")
    print(f"  - Tamaño de población (NP): {NP}")
    print(f"  - Factor de escala (F): {F}")
    print(f"  - Probabilidad de cruzamiento (CR): {CR}")
    print(f"  - Iteraciones máximas: {max_iter}")
    print()
    
    # Semillas de reproductibilidad
    seeds = [1, 2, 3, 4, 5]
    print(f"Semillas de reproductibilidad: {seeds}")
    print()
    
    # Ejecutar con múltiples semillas
    print("="*70)
    print("EJECUTANDO ALGORITMO CON MÚLTIPLES SEMILLAS")
    print("="*70)
    
    all_results, all_histories = run_multiple_seeds(
        seeds=seeds,
        D=D,
        bounds=bounds,
        NP=NP,
        F=F,
        CR=CR,
        max_iter=max_iter
    )
    
    # Imprimir resultados detallados
    print_detailed_results(all_results)
    
    # Graficar todas las curvas de convergencia
    print("\nGenerando gráficas comparativas...")
    plot_multiple_convergence(all_histories, seeds)
    plot_statistics(all_results)
    
    # Mostrar la mejor solución encontrada
    best_idx = np.argmin([r['best_fitness'] for r in all_results])
    best_result = all_results[best_idx]
    
    print(f"\nMEJOR SOLUCIÓN ENCONTRADA (Semilla {best_result['seed']}):")
    print("="*70)
    print(f"Mejor solución:")
    for i, val in enumerate(best_result['best_solution']):
        print(f"  x{i+1} = {val:.6f}")
    print(f"\nValor de fitness: {best_result['best_fitness']:.10e}")
    print(f"Distancia al óptimo: {best_result['best_fitness']:.10e}")
    print(f"Distancia euclidiana al (1,1,...,1): {best_result['distance_to_optimum']:.6f}")
    
    print("\n" + "="*70)
    print("Proceso completado exitosamente!")
    print("Archivos generados:")
    print("  - levy_surface.png")
    print("  - convergencia_multiples_semillas.png")
    print("  - estadisticas_semillas.png")
    print("="*70)


if __name__ == "__main__":
    main()
