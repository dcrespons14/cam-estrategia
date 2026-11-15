# Materiales del curso

El código Python está en `src/` y los ejercicios en `notebooks/`: los simuladores
de carrera en `src/race_models/` y el análisis de datos reales de F1 en
`src/race_analysis/`. Puedes leer y modificar ambos.

## En tu ordenador

Necesitas Git y Python 3.10 o posterior. Clona el repositorio; Git te pedirá un
usuario (escribe el que quieras) y la contraseña del curso:

    git clone https://cam-estrategia-aula.cam-estrategia.workers.dev/cam-estrategia.git
    cd cam-estrategia
    python -m pip install -e .

Abre los notebooks con Jupyter o VS Code. Para recibir las actualizaciones del
curso, ejecuta `git pull` desde la carpeta.

Para comprobar que todo funciona:

    python -m unittest discover tests

## En Colab

Abre los cuadernos desde https://github.com/dcrespons14/cam-estrategia-aula. La primera celda
pide la contraseña y clona este repositorio en la carpeta `curso-motorsport/`,
donde puedes leer y editar el código desde el panel Archivos. Tras modificar un
módulo ya importado, reinicia la sesión y vuelve a ejecutar las celdas de acceso
e imports. Si conservas la carpeta no se sobrescribe.

El almacenamiento de Colab es temporal: descarga tus cambios antes de cerrar y
guarda una copia del notebook en tu Drive si quieres conservar tus ejercicios.
