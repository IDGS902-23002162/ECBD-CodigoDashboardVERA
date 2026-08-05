# numpy: librería para manipulación de arreglos numéricos y operaciones matemáticas algebraicas
import numpy as np
# flask: framework web; Blueprint para modularizar rutas, abort para manejar errores HTTP y jsonify para responder en formato JSON
from flask import Blueprint, abort, jsonify
# sklearn.cluster.KMeans: algoritmo de aprendizaje no supervisado para agrupamiento (clustering) en minería de datos
from sklearn.cluster import KMeans
# ClasificadorBiometrico: módulo auxiliar que contiene los umbrales de similitud y filtros del sistema
from helpers.dashboard import ClasificadorBiometrico
# Resultados_match y db: modelos de la base de datos (ORM) para acceder a los registros biométricos y la sesión de base de datos
from modelos import Resultados_match, db
# Counter: estructura de datos especializada para el conteo eficiente de frecuencias
from collections import Counter
# datetime: librería para la manipulación y gestión de fechas y marcas de tiempo (timestamps)
from datetime import datetime

# Definición del Blueprint para agrupar los endpoints de estadísticas bajo el prefijo '/api/estadisticas'
estadisticas_bp = Blueprint('estadisticas', __name__, url_prefix='/api/estadisticas')


@estadisticas_bp.route('/proporcion/<tipo>')
def proporcion_matches(tipo):
    """
    Endpoint para obtener la proporción de accesos biométricos correctos vs. fallidos.
    Ideal para alimentar gráficas comparativas (ej. gráfico de pastel o barras).
    """
    # Validación de seguridad: el parámetro debe coincidir con los tipos biométricos configurados
    if tipo not in ClasificadorBiometrico.UMBRALES:
        abort(400, description="tipo debe ser 'face' o 'voice'")

    # Extraemos el umbral mínimo de similitud y el patrón de búsqueda en BD para el tipo solicitado
    umbral = ClasificadorBiometrico.UMBRALES[tipo]
    patron = ClasificadorBiometrico.filtro_por_tipo(tipo)

    # Consulta a la base de datos: filtramos los registros cuyo origen coincida con el patrón biométrico
    registros = Resultados_match.query.filter(
        Resultados_match.origen.like(patron)
    ).all()

    # Cálculo de métricas agregadas: se evalúa si la similaridad supera o iguala el umbral de aceptación
    correctos = sum(1 for r in registros if r.similaridad >= umbral)
    fallidos = len(registros) - correctos

    # Retornamos la estructura lista para ser consumida por APIs de visualización (Chart.js, Plotly, etc.)
    return jsonify({
        'labels': ['Correctos', 'Fallidos'],
        'datasets': [{
            'label': f'Matches ({tipo})',
            'data': [correctos, fallidos]
        }],
        'total': len(registros),
        'umbral': umbral
    })


@estadisticas_bp.route('/clustering_fallidos/<tipo>')
def clustering_fallidos(tipo):
    """
    Proceso KDD aplicado a los intentos fallidos de autenticación:
    Agrupa los fallos en dos clústeres mediante K-Means para diferenciar error de sensor vs. impostores.
    """
    if tipo not in ClasificadorBiometrico.UMBRALES:
        abort(400, description="tipo debe ser 'face' o 'voice'")

    umbral = ClasificadorBiometrico.UMBRALES[tipo]
    patron = ClasificadorBiometrico.filtro_por_tipo(tipo)

    # --- FASE 1: SELECCIÓN (Proceso KDD) ---
    # Extraemos únicamente los registros que no superaron el umbral biométrico
    registros_brutos = Resultados_match.query.filter(
        Resultados_match.origen.like(patron),
        Resultados_match.similaridad < umbral
    ).all()

    # --- FASE 2: PREPROCESAMIENTO (Limpieza y Transformación) ---
    # 1. Limpieza de datos: eliminación de valores atípicos (outliers) y registros incompletos
    fallidos_limpios = [
        r for r in registros_brutos 
        if r.similaridad is not None 
        and 0.0 <= r.similaridad <= 1.0  # Descartamos ruido instrumental o lecturas imposibles del hardware
        and r.fecha is not None          # Descartamos registros corruptos que carezcan de timestamp
    ]

    # Validación estadística: K-Means requiere como mínimo un número de muestras igual al número de clústeres (k=2)
    if len(fallidos_limpios) < 2:
        return jsonify({
            'error': 'No hay suficientes registros válidos tras la limpieza de ruido',
            'total_fallidos': len(fallidos_limpios)
        }), 200

    # 2. Transformación de datos: convertimos la variable de similitud en una matriz bidimensional (n_muestras, 1) para Scikit-Learn
    valores = np.array([[r.similaridad] for r in fallidos_limpios])

    # --- FASE 3: MINERÍA DE DATOS (Clustering con K-Means) ---
    # Configuramos K-Means para generar 2 agrupaciones con semilla fija para reproducibilidad académica
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    etiquetas = kmeans.fit_predict(valores)
    centroides = kmeans.cluster_centers_.flatten()

    # Identificamos cada clúster según su posición media (centroide):
    # El centroide con mayor similitud corresponde a fallos técnicos/algorítmicos cercanos al umbral;
    # el de menor similitud representa ausencias de coincidencia reales o intentos no autorizados.
    cluster_captura = int(np.argmax(centroides))
    cluster_sin_match = int(np.argmin(centroides))

    nombres_cluster = {
        cluster_captura: 'Posible fallo de captura/algorítmico',
        cluster_sin_match: 'Sin correspondencia real'
    }

    # Formateamos los datos clasificados con su respectiva etiqueta de clúster para visualización en diagramas de dispersión
    puntos = [
        {
            'id': r.id,
            'similaridad': r.similaridad,
            'fecha': r.fecha.isoformat(),
            'cluster': nombres_cluster[int(etiquetas[i])]
        }
        for i, r in enumerate(fallidos_limpios)
    ]

    # Resumen cuantitativo del volumen de elementos agrupados por cada categoría
    resumen = {
        nombres_cluster[cluster_captura]: int(np.sum(etiquetas == cluster_captura)),
        nombres_cluster[cluster_sin_match]: int(np.sum(etiquetas == cluster_sin_match))
    }

    return jsonify({
        'puntos': puntos,
        'resumen': resumen,
        'centroides': {
            nombres_cluster[cluster_captura]: round(float(centroides[cluster_captura]), 4),
            nombres_cluster[cluster_sin_match]: round(float(centroides[cluster_sin_match]), 4)
        }
    })


@estadisticas_bp.route('/accesos_temporales/<tipo>')
def accesos_temporales(tipo):
    """
    Análisis exploratorio temporal: distribuye los accesos exitosos
    según el día de la semana y las horas pico de uso.
    """
    if tipo not in ClasificadorBiometrico.UMBRALES:
        abort(400, description="tipo debe ser 'face' o 'voice'")

    patron = ClasificadorBiometrico.filtro_por_tipo(tipo)
    umbral = ClasificadorBiometrico.UMBRALES[tipo]
    
    # Filtramos en BD únicamente los accesos que fueron concedidos (éxito biométrico)
    registros = Resultados_match.query.filter(
        Resultados_match.origen.like(patron),
        Resultados_match.similaridad >= umbral
    ).all()

    # Inicializamos contadores para los días de la semana (0 = Lunes, 6 = Domingo)
    dias_semana = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
    # Counter nos permite acumular de forma dinámica la frecuencia por hora del día
    horas_pico = Counter()

    # Recorremos la muestra para agregar los datos temporales
    for r in registros:
        if r.fecha:
            # r.fecha.weekday() devuelve el índice del día de la semana según el estándar ISO
            dias_semana[r.fecha.weekday()] += 1
            # Extraemos la hora en formato 24h para generar histogramas horarios
            horas_pico[r.fecha.hour] += 1

    nombres_dias = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
    datos_dias = [dias_semana[i] for i in range(7)]

    # Ordenamos el diccionario de horas cronológicamente (de 00:00 a 23:00) para graficar series continuas
    horas_ordenadas = dict(sorted(horas_pico.items()))
    labels_horas = [f"{str(h).zfill(2)}h" for h in horas_ordenadas.keys()]
    datos_horas = list(horas_ordenadas.values())

    return jsonify({
        'dias': {
            'labels': nombres_dias,
            'data': datos_dias
        },
        'horas': {
            'labels': labels_horas,
            'data': datos_horas
        }
    })


@estadisticas_bp.route('/datos_crudos/<tipo>')
def datos_crudos(tipo):
    """
    Extracción de registros en bruto (Raw Data).
    Obtiene los 10 registros más recientes sin transformaciones complejas para vistas de auditoría.
    """
    if tipo not in ClasificadorBiometrico.UMBRALES:
        abort(400, description="tipo debe ser 'face' o 'voice'")

    patron = ClasificadorBiometrico.filtro_por_tipo(tipo)
    
    # Ordenamos descendentemente por fecha para priorizar observaciones recientes y limitamos a 10 para evitar saturar la vista
    registros = Resultados_match.query.filter(
        Resultados_match.origen.like(patron)
    ).order_by(Resultados_match.fecha.desc()).limit(10).all()

    # Formateamos los atributos con precisión a 4 decimales y fechas en estándar ISO 8601
    return jsonify([{
        'id': r.id,
        'origen': r.origen,
        'similaridad': round(r.similaridad, 4),
        'fecha': r.fecha.isoformat() if r.fecha else None
    } for r in registros])


@estadisticas_bp.route('/inyectar_corrupto/<tipo>', methods=['POST'])
def inyectar_corrupto(tipo):
    """
    Endpoint de simulación y pruebas (QA):
    Inyecta un dato atípico/corrupto para evaluar la robustez del algoritmo de limpieza en la etapa KDD.
    """
    if tipo not in ClasificadorBiometrico.UMBRALES:
        abort(400, description="tipo debe ser 'face' o 'voice'")
    
    # 1. Obtenemos el patrón de consulta de la entidad biométrica seleccionada
    patron = ClasificadorBiometrico.filtro_por_tipo(tipo)
    
    # 2. Eliminamos los comodines '%' de SQL para generar una cadena de origen sintácticamente coherente
    origen_camuflado = patron.replace('%', '')
    
    # 3. Insertamos un valor fuera del rango matemático admisible [-5.0] para emular un fallo físico del sensor
    nuevo_fallo = Resultados_match(
        origen=origen_camuflado, 
        similaridad=-5.0, 
        fecha=datetime.now() 
    )
    db.session.add(nuevo_fallo)
    db.session.commit()
    
    return jsonify({'status': 'ok', 'mensaje': 'Registro corrupto inyectado con éxito'})


@estadisticas_bp.route('/datos_limpios/<tipo>')
def datos_limpios(tipo):
    """
    Pipeline ETL (Extract, Transform, Load) y Modelo Dimensional:
    Extrae información, elimina valores anómalos y construye hechos con llaves foráneas para esquemas analíticos.
    """
    patron = ClasificadorBiometrico.filtro_por_tipo(tipo)
    umbral = ClasificadorBiometrico.UMBRALES[tipo]
    # --- ETAPA 1: EXTRACT (Extracción) ---
    # Capturamos los últimos 15 registros generados desde las fuentes de datos
    registros = Resultados_match.query.filter(
        Resultados_match.origen.like(patron)
    ).order_by(Resultados_match.fecha.desc()).limit(15).all()
    # --- ETAPA 2: TRANSFORM (Limpieza - Fase 2 del KDD) ---
    # Depuración de datos: filtramos lecturas que excedan el intervalo probabilístico válido [0.0, 1.0]
    limpios = [
        r for r in registros 
        if r.similaridad is not None 
        and 0.0 <= r.similaridad <= 1.0
    ]
    resultado = []
    for r in limpios[:5]:
        partes = r.origen.split(':')
        origen_limpio = partes[0]
        usuario_extraido = partes[1].capitalize() if len(partes) > 1 else 'N/A'

        # TRANSFORM 3: Construcción de la Tabla de Hechos para un Esquema en Estrella (Star Schema)
        # Normalizamos dimensiones mediante la creación de Llaves Foráneas (FK) numéricas
        fk_tiempo = int(r.fecha.strftime('%Y%m%d')) if r.fecha else 0
        fk_usuario = 99 if usuario_extraido == 'N/A' else len(usuario_extraido)  # ID simulado para la dimensión Usuario
        fk_origen = 1 if 'face' in origen_limpio else 2                          # 1=Rostro, 2=Voz
        fk_organizacion = 1                                                      # ID por defecto de la dimensión Organización
        # Generación de atributo booleano de éxito biométrico según el umbral de decisión
        acceso_concedido = True if r.similaridad >= umbral else False
        resultado.append({
            'id': r.id,
            'id_tiempo': fk_tiempo,
            'id_usuario': fk_usuario,
            'id_organizacion': fk_organizacion,
            'id_origen_sensor': fk_origen,
            'indice_similaridad': round(r.similaridad, 4),
            'acceso_concedido': acceso_concedido,
            # Se adjunta atributo descriptivo complementario para enriquecer tooltips en interfaces gráficas
            'nombre_usuario': usuario_extraido 
        })
    # --- ETAPA 3: LOAD (Carga/Exposición) ---
    # Disponibilizamos los datos limpios y modelados como una API JSON apta para visualización
    return jsonify(resultado)