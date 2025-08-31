# SnakeQL - Snake Game con Q-Learning

**Autor:** Sebastian Cardona Parra (SebastianCardona-P)

## 📝 Descripción

SnakeQL es una implementación del clásico juego Snake que utiliza Deep Q-Learning (DQL) para entrenar un agente de inteligencia artificial. El proyecto combina conceptos de aprendizaje por refuerzo con redes neuronales para crear un agente que aprende a jugar Snake de manera autónoma.

## 🎯 ¿Qué es Q-Learning?

Q-Learning es un algoritmo de aprendizaje por refuerzo que enseña a un agente a tomar decisiones óptimas en un entorno mediante la maximización de recompensas acumuladas. En este caso, el agente aprende a:
- Evitar colisiones con las paredes
- Evitar colisionar consigo mismo
- Encontrar y recolectar comida de manera eficiente
- Maximizar su puntuación

## 🏗️ Arquitectura del Proyecto

### Componentes Principales

1. **`agent.py`** - Núcleo del agente de Q-Learning
   - Implementa la red neuronal y la lógica de entrenamiento
   - Maneja la memoria de experiencias (Experience Replay)
   - Controla la exploración vs explotación (ε-greedy)

2. **`game.py`** - Motor del juego Snake
   - Implementa la lógica del juego
   - Maneja las colisiones y recompensas
   - Interfaz gráfica con Pygame

3. **`model.py`** - Red neuronal y entrenador
   - Red neuronal feedforward con PyTorch
   - Optimizador Adam y función de pérdida MSE
   - Guardado/carga de modelos entrenados

4. **`helper.py`** - Visualización del progreso
   - Gráficas en tiempo real del entrenamiento
   - Seguimiento de puntuaciones y promedio

### Estado del Agente (11 características)

El agente percibe el entorno mediante 11 características booleanas:
- **Detección de peligro**: Adelante, derecha, izquierda
- **Dirección actual**: Izquierda, derecha, arriba, abajo
- **Ubicación de la comida**: Relativa a la cabeza de la serpiente

### Acciones (3 posibles)

- `[1,0,0]` - Continuar recto
- `[0,1,0]` - Girar a la derecha
- `[0,0,1]` - Girar a la izquierda

### Sistema de Recompensas

- **+10** - Comer comida
- **-10** - Colisión (game over)
- **0** - Movimiento normal

## 🚀 Instalación

### Requisitos

```bash
pip install torch pygame matplotlib numpy ipython
```

### Clonación y Ejecución

```bash
git clone <tu-repositorio>
cd snakeQL
python agent.py
```

## 📊 Proceso de Entrenamiento

### Evolución del Aprendizaje

El entrenamiento muestra una progresión clara en el comportamiento del agente:

#### Fase Inicial - Aprendiendo a No Colisionar
![Aprendiendo a no colisionar](img/aprendiendo%20a%20no%20colisionar%20consigomismo.PNG)

En esta fase inicial, el agente aprende conceptos básicos como evitar colisionar consigo mismo y con las paredes.

#### Fase Intermedia - Mejorando Estrategias
![Entrenamiento Medio 1](img/entrenoMedio.PNG)
![Entrenamiento Medio 2](img/entrenoMedio1.PNG)

Durante el entrenamiento intermedio, el agente desarrolla estrategias más sofisticadas para recolectar comida de manera eficiente.

#### Fase Avanzada - Aplanamiento de la Curva
![Aplanamiento](img/apalnación.PNG)

En fases avanzadas, la curva de aprendizaje se aplana, indicando convergencia hacia una política óptima.

### Hiperparámetros

```python
MAX_MEMORY = 100,000      # Tamaño de memoria de experiencias
BATCH_SIZE = 1,000        # Tamaño del lote de entrenamiento
LEARNING_RATE = 0.001     # Tasa de aprendizaje
GAMMA = 0.9               # Factor de descuento
EPSILON = 80 - n_games    # Tasa de exploración decreciente
```

### Arquitectura de la Red Neuronal

```
Input Layer:    11 neuronas (estado del juego)
Hidden Layer:   256 neuronas (ReLU)
Output Layer:   3 neuronas (acciones posibles)
```

## ⚠️ Limitaciones Actuales

1. **Convergencia Lenta**: El entrenamiento puede requerir miles de juegos
2. **Exploración Limitada**: La estrategia ε-greedy podría no ser óptima
3. **Estado Simple**: Solo considera información local inmediata
4. **Sin Planificación**: No implementa búsqueda de caminos a largo plazo
5. **Memoria Fija**: El tamaño de memoria de experiencias es estático

## 🔧 Posibles Mejoras

### Arquitectura del Modelo
- **Double DQN**: Reducir sobreestimación de valores Q
- **Dueling DQN**: Separar estimación de valor y ventaja
- **Rainbow DQN**: Combinar múltiples mejoras (PER, Noisy Networks, etc.)

### Representación del Estado
- **Información Global**: Incluir todo el tablero como imagen
- **CNN**: Usar redes convolucionales para procesar el estado visual
- **Memoria Temporal**: Considerar estados previos (LSTM/GRU)

### Estrategias de Exploración
- **UCB**: Upper Confidence Bound
- **Thompson Sampling**: Muestreo bayesiano
- **Curiosity-Driven**: Exploración basada en novedad

### Optimizaciones de Entrenamiento
- **Prioritized Experience Replay**: Priorizar experiencias importantes
- **N-Step Learning**: Aprendizaje multi-paso
- **Distributional RL**: Modelar distribución completa de recompensas

## 📈 Métricas de Rendimiento

- **Puntuación Promedio**: Seguimiento del progreso a largo plazo
- **Juegos hasta Convergencia**: ~500-1000 juegos típicamente
- **Puntuación Máxima Observada**: Variable según configuración
- **Eficiencia de Muestreo**: Experiencias necesarias para convergencia

## 🛠️ Configuración Avanzada

### Modificar Hiperparámetros

```python
# En agent.py
MAX_MEMORY = 100_000    # Ajustar memoria
BATCH_SIZE = 1000       # Tamaño de lote
LR = 0.001              # Tasa de aprendizaje

# En la clase Agent
self.gamma = 0.9        # Factor de descuento
self.epsilon = 80 - self.n_games  # Exploración
```

### Cambiar Arquitectura de Red

```python
# En model.py
self.model = Linear_QNet(11, 512, 3)  # Más neuronas ocultas
# O agregar más capas:
self.linear1 = nn.Linear(input_size, 256)
self.linear2 = nn.Linear(256, 256)
self.linear3 = nn.Linear(256, output_size)
```

## 📚 Referencias y Recursos

- [Deep Q-Learning Paper](https://arxiv.org/abs/1312.5602)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Pygame Documentation](https://www.pygame.org/docs/)
- [Reinforcement Learning: An Introduction - Sutton & Barto](http://incompleteideas.net/book/the-book.html)

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:
1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📄 Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo [LICENSE](LICENSE) para detalles.

---

**Desarrollado con ❤️ por Sebastian Cardona Parra**
