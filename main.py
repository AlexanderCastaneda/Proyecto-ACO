'''
Se implementan las librerías de:

NumPy: Que tienen como fin la aplicación en computación científica de manipulación de matrices y vectores multidimensionales, también cálculos de simulación aleatoria.

networkkx: Según nvidia, esta es una librería que se implementa para el análisis de grafos complejos (Recordemos que aprendimos acerca de estos grafos en el 
            curso de matemática discreta)

matplotlib: Una librería popular de Python, cuyo objetivo es similar al de Matlab, que consta de renderizar de forma grafica y por de una interfaz gráficos, 
            en nuestro ejemplo mostrarnos de forma grafica los nodos y las aristas de estos mismos.
'''

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import random

'''
En el siguiente Bloque de código, se busca establecer las variables los principales parámetros de nuestro algoritmo, teniendo en cuenta que consiste en una 
asociación de estigmergia semántica y una combinación de la segregación de feromonas planteadas por K Krishnand y D. Ghose en 2005. Donde se puede 
afirmar a grandes rasgos la intensidad de las feromonas.

Por consiguiente se establece una colonia de 20 hormigas (Sí, algo pequeña =D), y se realizan 50 iteraciones (básicamente mandar a nuestra colonia de 
hormigas 50 veces (Pobres hormigas =D))

Acá es donde entra la magia científica, se debe tener en cuenta el factor evaporación de la feromonona, la influencia de la feromona y la influencia de 
la distancia de dicha feromona, lógicamente a cada una de estas se le agrega un valor.
'''
num_hormigas = 20            # Número de hormigas en la colonia
num_iteraciones = 50         # Iteraciones totales
factor_evaporacion = 0.5     # Factor de evaporación de feromonas
influencia_feromona = 1.0    # Importancia de la feromona (α)
influencia_distancia = 2.0   # Importancia de la heurística (β)
feromona_inicial = 0.1       # Nivel inicial de feromona

'''
En esta parte, se crea una variable llamada laberinto; básicamente consiste en implementar la función nx.Graph(), donde esta según la documentación oficial 
consiste en hacer la creación de un grafico vacío, sin nodos y sin aristas.
'''
laberinto = nx.Graph()

'''
Para el siguiente fragmento se crean los nodos de nuestro grafo en este caso laberinto, lógicamente por decisión de nosotros deseamos que establecer que 
el punto de partida y llegada sean "A" y "B"

Nuestro grafo cuenta con 6 nodos.

Posterior a esto se le añaden los nodos a nuestra variable laberinto establecida anteriormente (era un grafico vacío, ahora tiene 6 nodos =D)

¿Pero que es de un grafico con nodos y sin aristas (donde estas son los posibles caminos a recorrer)? acá es donde entra en interacción el diccionario 
conexiones estas son las representaciones de nuestras aristas en la gráfica
'''

nodos = ["A", "C", "D", "E", "F", "B"]
laberinto.add_nodes_from(nodos)

conexiones = [
    ("A", "C", 2),
    ("A", "D", 4),
    ("C", "E", 2),
    ("D", "E", 3),
    ("E", "F", 1),
    ("F", "B", 2),
    ("D", "B", 7)
]

'''
En el siguiente ciclo for, se busca recorrer todo el diccionario de conexiones, donde se puede expresar de la 
siguiente forma (u = "A", v = "C", peso = 2). Esto teniendo en cuenta el primer elemento del diccionario conexiones.

Dado que se recorre dad elemento seste se añade en el grafo llamado laberinto por medio de la función .add_edge,donde 
según la documentación esta función se implementa para añadir las aristas o bordes a un grafo, es una función propia de  networkx, por otro 
lado se le asignan los pesos a cada arista y también un peso de presencia de feromonas que es igual a las establecidas al inicio de nuestro programa.
'''

for u, v, peso in conexiones:
    laberinto.add_edge(u, v, peso=peso, feromona=feromona_inicial)
'''
ahora se establece una función para que la hormiga en este caso elija el siguiente nodo a avanzar en base a su posición actual y en relación a los nodos visitados, los 
cuales deben tener un determinado valor de feromonas presentes.

Para esto se establece una variable vecinos que es igual a la lista de laberinto (recordemos que nuestro laberinto es un grafo con nodos y aristas ya establecidos =D). 

Por consiguiente en vecinos = list(laberinto.neighbors(actual)) lo implementa la función .neighbors() Esta es una función propia de networkx donde según la 
documentación esta es equivalente a predecessors(). Lo que hace esta función es devolver una iteración sobre los nodos vecinos a un nodo dado (actual), lógicamente 
debe haber una conexión por medio de una arista o borde para que esta sea valida.

En la siguiente línea se hace una compresión de listas donde a partir de una lista se crea otra lista en, entonces para cada 
nodo "v" (recordemos que v es el segundo dato de cada elemento de nuestro diccionario conexiones (aristas =D) entonces si cada nodo "v" no se encuentra 
en la lista de nodos ya visitados este se considera para la nueva lista.

Dicho de otro modo, esta línea se encarga de hacer un filtrado de los posibles nodos validos a visitar, y así evitar en un bucle infinito donde 
la hormiga vuela a pasar por el mismo nodo de forma infinita.
'''
def elegir_siguiente_nodo(actual, visitados):
    vecinos = list(laberinto.neighbors(actual))
    vecinos = [v for v in vecinos if v not in visitados]

    if not vecinos:
        return None
    
    '''
    En lo que resta de la función elegir_siguiente_nodo,nos cotramos con el siguiente ciclo for. En esta parte, 
    se busca hacer un recorrido de todos los elementos "v" de la lista vecinos.
    Dentro del ciclo se declara una variable llamada datos, esta es igual al valor actual de la lista laberinto.

    Por otro lado se establece un valor para la variable feromona, donde esta es igual a lo capturado por la variable datos y elevado a la potencia de influencia_feromona (1.0)

    Tambien, esta la variable de la heuritica la cual es la división de 1.0 la varialbe datos y este resultado elevado al la potencia de influencia_distancia (2.0)

    Para finalizar estos valores se multiplican y se añaden al final de la lista probabilidades, nombrada anteriormente. Al final se realiza una 
    normalización para la variable probabilidades, donde esta crea una array o vector de probabilidades. Después se realiza la división de las probabilidades y las divide por la sumatoria de todas las probabilidades posibles (esto en términos de caminos posibles). Esto se traduce como un proceso de normalización para que la hormiga pueda escoger el próximo camino de forma probabilística.

    '''

    probabilidades = [] #Se crea una lista llamada probabilidades la cual usaremos mas adelante para almacenar datos importantes y muy relacionados con los pesos de las feromonas y heuristica
    for v in vecinos:
        datos = laberinto[actual][v]
        feromona = datos["feromona"] ** influencia_feromona
        heuristica = (1.0 / datos["peso"]) ** influencia_distancia
        probabilidades.append(feromona * heuristica)

    probabilidades = np.array(probabilidades)
    probabilidades /= probabilidades.sum()

    return random.choices(vecinos, weights=probabilidades, k=1)[0]


'''
Para la función construir_camino se realiza lo siguiente:
primero se establece el punto de inicio esto se logra gracias a variable camino = ["A"] después, se inicia un ciclo while
donde este tomoa la ultima posición del vector camino y analiza que sea diferente de "B"

Mientras esto sea así, se ha de ejecutar una evaluación de la variable siguiente, esta variable hace un llamado a la función elegir_siguiente_nodo 
(esta función fue la primera que se creó) y se le ha de pasar como parámetros el ultimo valor en posición del vector camino (es decir el nodo actual de la hormiga) 
y la lista camino (esta lista es de todos los nodos ya visitados).

Después se ejecuta el condicional donde se evalúa la variable siguiente, y en caso que esta no devuelva nada (es decir la hormiga se encuentre en un callejón sin salida)
valido va a retornar nada pro consiguente se añade siguiente a la lista de camino. 
'''
def construir_camino():
    camino = ["A"] # se inicia el camino en el nodo a
    while camino[-1] != "B":
        siguiente = elegir_siguiente_nodo(camino[-1], camino)
        if siguiente is None:
            return None
        camino.append(siguiente)
    return camino

'''
A continuación el la función calcular_longitud
es portante recalcar que a esta función se le pasa como parámetro el vector camino

primero se declara una variable longitud inicializada en 0, del mismo modo este valor longitud es el que se busca retornar.

Posterior a la declaración de la variable longitud, se inicia una iteraion de un ciclo for, donde se busca evaluar cada elemento dentro dentro 
del vectro camino hasta su ultima posición

en cada interacion se ha de efectuar la sumatoria de la obtenicon de los nodos del segmento actual camino[i] y el nodo del fin de dicho segemento camino[i+1]. 
Esto se hace con el fin de poder acceder al peso de cada arista o borde, y sí, esta esla forma en la que la librería networkx me perite acceder a los atributos 
de las aristas que se conectan a dos nodos. 
'''

def calcular_longitud(camino):
    longitud = 0
    for i in range(len(camino) - 1):
        longitud += laberinto[camino[i]][camino[i+1]]["peso"]
    return longitud

'''
Después de esto iniciamos la ejecución de nuestro algoritmo

Primero que todo establecemos una variable para el mejor camino (mejor_camino) y la inicializamos sin nada dentro "none"
tamgien se inicializa la variable mejor_longitud que es un float sin valor alguno asta el momento

Después es crea una lista llamada todos los caminos, la cual se encargara de almacenar todos los caminos recorridos por las hormigas.

Ahora como se ha decidido hacer una iteración de 50 despliegues de nuestra colonia de hormigas se ha de tener esto como parámetro a validar 
en la ejecución de nuestro programa. Por lo tanto Enel ciclo for se realiza esta iteración basada en dicho rango.

Internamente se debe tener en cuenta que en cada despliegue de hormigas se debe si o si hacer un envio de 20 hormigas (num_hormigas) donde cada
 una ha de construir un recorrido, por eso esta el camino = construir_camino()

Del mismo modo se analizan las mejores longitudes y se actualian estas mismas.

Después dentro del ciclo for de iteración (nuestro ciclo principal) se inicia otro for en donde para cada u y v (estos son nodos que se conectar
para formar una arista =D) se hace una asignación de peso de feromona, teniendo en cuenta que se resta este valor y así emular el comportamiento que si un camino no se usa este pierde a tener peso en feromonas y por consiguiente es menos llamativo para las hormigas, de este modo se hace una evaporación controlado de feromonas.
'''

mejor_camino = None
mejor_longitud = float("inf")

todos_los_caminos = []

for iteracion in range(num_iteraciones):
    caminos = []

    for _ in range(num_hormigas):
        camino = construir_camino()
        if camino:
            longitud = calcular_longitud(camino)
            caminos.append((camino, longitud))
            todos_los_caminos.append(camino)

            if longitud < mejor_longitud:
                mejor_camino = camino
                mejor_longitud = longitud

    for u, v in laberinto.edges:
        laberinto[u][v]["feromona"] *= (1 - factor_evaporacion)

    for camino, longitud in caminos:
        deposito = 1.0 / longitud
        for i in range(len(camino) - 1):
            u, v = camino[i], camino[i+1]
            laberinto[u][v]["feromona"] += deposito

    print(f"Iteración {iteracion+1}: Mejor longitud hasta ahora = {mejor_longitud}")

"""
A partir de este punto se realiza una visualizacion de los resultados de forma grafica y por consola (terminal)
"""
pos = nx.spring_layout(laberinto, seed=42)

'''
Configuramos medidas del grafo en pantalla y colores
'''
plt.figure(figsize=(8,6))
nx.draw(laberinto, pos, with_labels=True, node_size=800, node_color="lightblue")

'''
Mostrar pesos y feromonas
'''
etiquetas = {(u, v): f"{laberinto[u][v]['peso']}|{laberinto[u][v]['feromona']:.2f}" for u,v in laberinto.edges}
nx.draw_networkx_edge_labels(laberinto, pos, edge_labels=etiquetas)

'''
En esta parte se dibujan algunos caminos recorridos por las hormigas, solo mostramos algunos dados que si se colocan todos en pantalla,
serian demasiados, recordemos que son 20 hormigas por cada iteracion 20*50 = 1000 posibles rutas tomadas.
'''
colores = ["gray", "blue", "green", "orange", "purple"]
for idx, camino in enumerate(todos_los_caminos[:100]):
    aristas = [(camino[i], camino[i+1]) for i in range(len(camino)-1)]
    nx.draw_networkx_edges(laberinto, pos, edgelist=aristas, width=2, style="dashed", edge_color=colores[idx % len(colores)])

'''
El siguiente fragmento se usa para resaltar el camino mas optimo, se ha reservado el color rojo para este y resaltado este mismo.
'''
aristas_mejor = [(mejor_camino[i], mejor_camino[i+1]) for i in range(len(mejor_camino)-1)]
nx.draw_networkx_edges(laberinto, pos, edgelist=aristas_mejor, width=3, edge_color="red")

plt.show()