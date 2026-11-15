# Curso de estrategia: de Cero a Motorsport

Repositorio del curso de estrategia de Cero a Motorsport, desarrollado en Python. El objetivo es aprender a construir modelos de carrera, comparar decisiones bajo incertidumbre y entrenar agentes capaces de tomar decisiones estratégicas.

El repositorio contiene dos proyectos: un modelo de carrera simplificado de Formula E orientado a las simulaciones Monte Carlo y un modelo de carrera completo de Formula 1 orientado al aprendizaje por refuerzo.

## Formula E: Modelo de carrera simplificado y Monte Carlo

En esta parte construiremos un modelo de carrera simplificado en el que la única decisión estratégica será cuándo activar los Attack Modes.

El modelo permite aislar el efecto que los Attack Modes tienen en la estrategia de otros factores como la gestión de energía o el Pit Boost.

El objetivo es entender qué son las soluciones estocásticas y cómo interpretar los resultados de una simulación Monte Carlo.

Los ejemplos ejecutables están en `notebooks/3.8 - Caso práctico simulaciones Monte Carlo/`:

- `race_example.ipynb`: simula una carrera y dibuja las posiciones.
- `monte_carlo_example.ipynb`: compara vueltas de activación para un piloto con
  1.000 carreras por estrategia, mostrando posición media y puntos medios
  (25–18–15–12–10–8–6–4–2–1). Cada estrategia utiliza los mismos escenarios de rivales.

Todas las simulaciones utilizan una sola instancia de `RaceConfig`, que incluye
las reglas de Attack Mode. Los resultados la conservan en `result.race_config`.

```python
from race_models.fe.config import RaceConfig
from race_models.fe.engine.simulator import simulate_race
from race_models.fe.monte_carlo import run_monte_carlo

race_config = RaceConfig(activations=2, duration=3)
race = simulate_race(race_config, seed=42)
experiment = run_monte_carlo(
    race_config, starting_position=1,
    activation_plans=[(3, 10), (6, 15)], simulations=1000, seed=42,
)
```

La función `run_monte_carlo` está en `race_models.fe.monte_carlo`. Acepta planes
de una o varias activaciones y conserva los planes fijos de otros pilotos.
Una semilla entera reproduce el experimento; `None` genera uno nuevo. Se mantienen
las reglas del simulador, incluidas las activaciones tardías que no aprovechan
toda su duración. Los resultados describen este modelo simplificado.

## Formula 1: Modelo de carrera completo y aprendizaje por refuerzo

En esta parte desarrollaremos progresivamente un modelo de carrera más completo, con los componentes necesarios para estudiar decisiones de estrategia: ritmo, neumáticos y degradación, tráfico, paradas en boxes y neutralizaciones.

Después, utilizaremos ese entorno para desarrollar un sistema de aprendizaje por refuerzo para entrenar agentes y evaluar sus decisiones.

## Organización prevista

```text
curso-estrategia-zero-a-motorsport/
├── README.md
├── pyproject.toml              # Configuración del proyecto y dependencias
├── src/
│   └── motorsport_strategy/
│       ├── fe/                 # Simulación, Attack Modes y Monte Carlo
│       └── f1/                 # Simulación de carrera de F1
│           ├── models/         # Ritmo, neumáticos, tráfico, paradas e incidentes
│           └── rl/             # Entorno, redes, entrenamiento y evaluación
├── notebooks/
│   ├── fe/                     # Lecciones y experimentos de Formula E
│   └── f1/                     # Lecciones y experimentos de Formula 1
├── configs/                    # Parámetros de escenarios y experimentos
├── scripts/                    # Ejecución de simulaciones y entrenamiento
├── tests/                      # Pruebas de las reglas y del simulador
├── data/                       # Datos de entrada y datos procesados
├── outputs/                    # Resultados generados, excluidos de Git
└── docs/                       # Supuestos y documentación de los modelos
```

## Instalación y uso

Las instrucciones de instalación y los primeros ejemplos ejecutables se añadirán cuando esté disponible la configuración del proyecto Python.
