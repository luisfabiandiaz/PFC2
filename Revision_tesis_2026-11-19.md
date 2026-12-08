# Revisión completa de la tesis (19/11/2026)

La revisión la hicieron seis agentes en paralelo, todos en modo de solo lectura, cada uno con una parte:

- preliminares y capítulo 1;
- capítulo 2;
- estadística y estado del arte;
- capítulo 3, contrastado con el código;
- capítulo 4;
- bibliografía, con verificación web y con los PDF de `Latex/Papers`.

Los hallazgos marcados con ✔ los comprobé yo después contra el texto. Las rutas son relativas a `Latex/`.

## Lo que está bien

- Las 45 claves citadas existen en `Bibliog.bib`. Ninguna referencia es inventada: autores, años, revistas y páginas coinciden con las fuentes en 42 de 45 entradas. Solo `Hamdi2022` está en el `.bib` sin citarse.
- Todos los ejemplos numéricos de los capítulos 2, 2.7–2.8 y 3 se recalcularon y son correctos. `identidades.py` verifica 54 de 54 identidades.
- Las fórmulas del capítulo 3 coinciden con `astcc/`: el reparto de α, el número de réplicas, Besag–Clifford por lotes, la fluctuación corregida, min-P, el tamaño de efecto, la regla de admisibles con z y el Jaccard.
- Las cifras del capítulo 4 son coherentes entre secciones, y todas las `\ref` y `\cite` resuelven.
- **Dos puntos introductorios:** prácticamente no hay. Solo `Cap_3.tex:790` ("no es fiable: se toma") y la plantilla de Agradecimientos.
- **Negrita dentro de la prosa:** no hay ninguna. Las negritas que quedan son rótulos y encabezados (sección D).

---

## A. Errores de contenido (prioridad alta)

### Partes sin escribir
1. ✔ `preliminares/Resumen.tex`, `Abstract.tex` y `Agradecimientos.tex` siguen siendo la plantilla. Agradecimientos además trae "alma matter", que debe ser *alma mater*.
2. ✔ `capitulos/conclusiones.tex` es la plantilla, como se esperaba.
3. ✔ `Cap_EA.tex:217`: el PDF muestra literalmente **"Por verificar"** en la tabla del estado del arte. El procedimiento de Watanabe y Suzuki (2021, arXiv 1906.03886) prueba (K,H) en secuencia al nivel α sin corregir por multiplicidad, así que la celda debe llevar `$\times$`. También hay que borrar el comentario de las líneas 213–216.

### Capítulo 3
4. ✔ `Cap_3.tex:830-840`: la **tabla de calibración tiene cifras de una versión anterior** del experimento E3. Los valores actuales de `Resultados/Calibracion/E3_tipoI_semirreal.txt`, como media / máximo, son:

   | Nula | Laborable | Feriado |
   |---|---|---|
   | Poisson | 0.40 / 0.84 | 0.76 / **0.99** |
   | Cuasi-Poisson | 0.03 / **0.20** | 0.01 / **0.07** |
   | Gamma–Poisson | 0.02 / **0.12** | 0.06 / **0.47** |
   | Bootstrap sin corrección | 0.06 / **0.10** | 0.11 / **0.36** |
   | Bootstrap corregido | **0.04 / 0.06** | 0.09 / **0.34** |

   Hay tres ajustes de texto ligados a esa tabla:
   - `:853`: "media 0.044 y mediana 0.042" → "media y mediana 0.042".
   - `:859`: "máximo de 0.30" → "0.29" (según E5).
   - Con los datos nuevos, el bootstrap corregido no supera 0.06 en ningún bloque laborable, y eso se puede decir.
5. ✔ `Cap_3.tex:306-308` y `:460-461` siguen diciendo que entre tipos de corte "la comparación se hace con p-valores calibrados", y la regla vigente usa **z**. Reescribir. En el ejemplo de 306, z_fil ≈ 23.0 frente a z_col ≈ 12.7.
6. ✔ `Cap_3.tex:915`: atribución errónea a SigTree. Hu et al. (Sec. 3.4) no dividen α entre el número de pruebas del árbol, sino entre |Q| (el número de categorías) en cada nodo. `Cap_Estadistica.tex:401` lo dice bien.
7. ✔ `Cap_3.tex:617-624`: con α_B = 0.01 corresponden 200 réplicas, no 999, y el p-valor mínimo es ≈ 0.005. Los valores 0.002, 0.004 y 0.001 del ejemplo no son alcanzables. Ajustar los números o subir α_B.
8. ✔ `Cap_3.tex:524-526`: "a lo sumo quince filas… se resuelven de forma exacta". El grupo de 15 filas del feriado pasa el límite de 14 y usa el 2-medias. Precisarlo.
9. `Cap_3.tex:1145`, `1183-1186` y `1293`: "200 inicializaciones, cada una con búsqueda local". La base de ST-CC sale de `cgc` sin búsqueda local; la búsqueda local solo se usa en las bases C5 y C6 de sensibilidad.
10. `Cap_3.tex:817-819`: los datos semirreales de E3 se generan con el bootstrap **sin** la corrección `eq:prop-fluctuacion`.
11. Hay seis inexactitudes menores en el capítulo 3:
    - `:663` habla de "dos tipos de hojas" y las homogéneas incluyen las de efecto menor.
    - `:892` dice "las tres búsquedas", pero el corte conjunto solo se busca si hace falta.
    - `:1205` dice "se procesan en paralelo", cuando en realidad se procesan en serie.
    - `:1055` dice "deja de cambiar" y debería ser "prácticamente deja de cambiar".
    - `:51` dice "coincide con la devianza" y es la mitad de la devianza.
    - En `:621` y `:1173`, "supera δ" debería ser "alcanza o supera δ".

### Capítulo 2
12. ✔ `Cap_2.tex:709-711`: "C5 … es la diferencia que motiva su elección en esta tesis" **contradice** la base vigente. Cambiar a "…la hace relevante como análisis de sensibilidad".
13. ✔ `Cap_2.tex:478-479`: "mide cuánto se parece cada distribución condicional a la marginal" está invertido. La información mutua mide cuánto **se aleja**.
14. ✔ `Cap_2.tex:1222`: "La literatura de la que parte ST-CC … \cite{Wu2022}" es un anacronismo, porque Wu2022 es posterior a Liu2021. Citar Wu2020 o reformular.
15. ✔ `Cap_2.tex:1078`: excluye "el Día de los Veteranos", pero el 11/11/2017 fue sábado y los 12 días del script solo excluyen el 22 y el 23. Quitar la mención o aclararla.
16. Hay nueve precisiones de rigor en el capítulo 2:
    - `:939-963`: la hipótesis de positividad de la Proposición de descomposición no restringe nada. La demostración necesita aproximaciones estrictamente positivas, es decir, sin filas ni columnas nulas dentro de un bloque.
    - `:536` dice "en esta tesis es la media del bloque", y eso solo vale en C2.
    - `:593` llama "más simple" a la base C2, cuando es C1.
    - `:107` presenta O/N como estimación de π en general, y solo lo es en el modelo saturado.
    - `:506` dice "un dato es más probable cuanto más cerca de la media", y lo correcto es "una media es más verosímil cuanto más cerca del dato".
    - `:1225` dice que la divergencia de `cgc` "coincide", pero coincide salvo una constante.
    - `:1045` dice que "subestimaría la evidencia en un factor D", y lo que se divide entre D es el estadístico.
    - `:361-364` dice "el error", y debería ser "la varianza".
    - `:757` hace una referencia a la propia sección.

### Capítulo 1
17. ✔ `Cap_1.tex:47-49`: "alrededor de diez millones de viajes … agregados en 66 regiones". Los 10 millones son todos los viajes de Nueva York; las matrices de Manhattan suman 3.6 y 2.4 millones.
18. `Cap_1.tex`: la Introducción **nunca nombra AST-CC** y no menciona el bootstrap de días.
19. `Cap_1.tex:20-27`: los ejemplos de catálogos sísmicos y monitoreo ambiental se respaldan solo con `\cite{Liu2021}`, que es de taxis.
20. `Cap_1.tex:65-67`: "\cite{Liu2021} reconocieron parte de esta limitación" no tiene respaldo; esa observación es de la tesis.
21. `Cap_1.tex:106-107`: afirma que el método se aplica a otros dominios, cosa que no se demostró. Suavizar.
22. `Cap_1.tex` (OE2): "la selección del mejor corte" no refleja la regla vigente de z entre cortes admisibles.
23. `Cap_1.tex:208-251`: el cronograma se presenta como plan futuro. Decide si lo mantienes como histórico o lo quitas.

### Capítulo 4
24. ✔ `Cap_4.tex:909`: "en el intervalo de 04--08" debe ser **04–06**, el intervalo de la tabla (04–08 es el grupo).
25. `Cap_4.tex:33-36`: el feriado de noviembre incluye Acción de Gracias, pero eso solo se dice en la línea 916. Decirlo en 4.1.
26. `Cap_4.tex:190-243`: con f = 1.5, la Tabla de potencia da 0.98 y la de patrones da 1.00. Una cuenta patrones y la otra réplicas; aclararlo en los pies de tabla.
27. `Cap_4.tex:412`: "apenas mejora… 2 448 frente a 2 448" → "no mejora".
28. `Cap_4.tex:574`: "cada corte demuestra" → "indica con fundamento", como en 348 y 1037.

### Estadística y estado del arte
29. `Cap_EA.tex:212`: HICCAM aparece con ✓ en "Estructura local", pero el texto dice que no refina bloques desde dentro. Renombrar la columna como "local o jerárquica".
30. `Cap_EA.tex:14-15`, `250` y `282`: dice "una prueba de hipótesis y no un umbral heurístico" y "controla el error". Hay que matizarlo con δ y con que el control es aproximado.
31. `Cap_EA.tex:131-133`: AST-CC no "se apoya" en la prueba de Watanabe y Suzuki.
32. `Cap_Estadistica.tex:441-457`: a la tabla SigTree frente a AST-CC le falta la fila "Elección de la división", con menor p-valor en SigTree y mayor z entre admisibles en AST-CC.
33. Hay diez precisiones estadísticas:
    - `:131` dice que Phipson y Smyth dan una prueba "exacta"; es válida, y exacta solo sin empates.
    - `:188`: 1−(1−α)^M exige pruebas independientes con todas las nulas ciertas.
    - `:120`: p ≈ 0.04 corresponde a G²; con X² es 0.046.
    - `:158`: la prueba es exacta con conteos de Poisson independientes **o** multinomiales.
    - `:258`: falta la razón por la que falla dividir la muestra, según Gao2024.
    - `:283`: falta la palabra "independientes".
    - `:320` confunde heterogeneidad con dependencia.
    - `:337`: las letras a y b chocan con la notación de filas y columnas.
    - `:372`: la nula global de SigTree es la intersección de nulas por pares.
    - `:390`: la redacción sobre los componentes del estadístico.

---

## B. Citas y bibliografía

34. **Las citas usadas como sujeto se imprimen mal.** El preámbulo no carga `natbib`, y con `apalike` una frase como `\cite{Liu2021} propusieron` sale "[Liu et al., 2021] propusieron". Hay unas 40 así. Recomendación: `\usepackage{natbib}`, `\citet{}` cuando la cita es sujeto y `\citep{}` en los demás casos.
35. Entradas que hay que corregir en el `.bib`:
    - **Roy2008:** `booktitle = {Advances in Neural Information Processing Systems 21 (NIPS 2008)}` y `pages = {1377--1384}`.
    - **Castanho2024:** `pages = {bbae342}`.
    - **Neves2022:** el nombre correcto es `Finamore, Anna C.`
36. Trabajos que se nombran sin cita:
    - el paquete `clustering-geodata-cubes` (Nattino et al., 2022, JOSS 7(72):4032, doi:10.21105/joss.04032), en `Cap_2:1226` y `Cap_4:63`;
    - BSig (Henriques y Madeira, DMKD 32(1):124–161), en `Cap_EA:43`;
    - BIC (Schwarz, 1978), en `Cap_3:380`;
    - la silueta (Rousseeuw, 1987), en `Cap_2:1145`, `1202` y `Cap_4:942`;
    - la URL de los datos de la TLC, en `Cap_2:1072`;
    - Besag y Clifford, en `Cap_4:82`.
37. Atribuciones que hay que matizar:
    - `Cap_2:365`: Csiszár no "introdujo" la I-divergencia; usa ese nombre para la divergencia de Kullback–Leibler.
    - `Cap_3:961-966`: la variante por lotes es "inspirada en" Besag y Clifford, no su regla exacta.
    - `Cap_EA:158`: "comparada con" head/tail breaks → "combinada con".
    - `Cap_EA:162-182`: no se pudo confirmar que Mishra2025 use datos de Nueva York ni la crítica a los focos en el centro.
    - `Cap_Estadistica:375`: la referencia correcta es Sec. 1, no Sec. 3.
    - `Cap_Estadistica:411`: Hu et al. señalan "dos limitaciones principales y una tercera", no tres.
    - `Cap_2:604-607`: el localizador debe ir en orden "Teorema 2 y Lema 3". Unos veinte localizadores de Banerjee y Agresti son plausibles, pero no se cotejaron página a página.
38. Opcional: añadir el DOI a 20 entradas. La lista está en el informe del agente; apalike no lo imprime.

---

## C. Siglas

39. `AST-CC` nunca se escribe con `\ac` (aparece 57 veces a mano). Con `printonlyused`, **no saldrá en la lista de abreviaturas** ni se define en su primera aparición. Usar `\ac{AST-CC}` la primera vez, en el capítulo 1.
40. Faltan en `abreviaturas.tex`: FWER (18 usos), FDR, BIC y OE.
41. La sigla aparece escrita de dos formas, `BBAC\_I` (cap. 2) y `BBAC$_I$` (caps. 3 y 4). Unificar.

---

## D. Estilo (tus reglas)

**Dos puntos:** solo `Cap_3.tex:790`. Cambiar "no es fiable: se toma" por "no es fiable, por lo que se toma".

**Negrita en párrafos:** no hay ninguna dentro de la prosa. **Necesito que decidas sobre los rótulos en negrita al inicio de un párrafo o ítem:**

| Archivo | `\paragraph{}` | Rótulos `\textbf` al inicio de un ítem |
|---|---|---|
| Cap_3 | 12 (647, 655, 663, 816, 1017, 1044, 1218, 1240, 1250, 1257, 1265, 1342) | 24: las cuatro etapas, los nulos, Columnas/Filas/Conjunto, "Puerta ómnibus"…, los tres hechos y las ocho limitaciones |
| Cap_Estadistica | 3 (209, 289, 318) | 3 (264, 269, 275) |
| Cap_EA | — | 3 "Diferencia con la propuesta." (68, 125, 173) |

Además hay encabezados de tabla en negrita en los capítulos 1, 2, 3 y en estadística y estado del arte. Lo normal es que se queden.

**Cursiva en español:**
- `Cap_4.tex:306, 310, 616, 627, 731, 739`: `\emph{Escenario realista}`, `\emph{Periodo laborable}` y similares como rótulos de fila en tablas.
- Nombres propios en cursiva, que no es coherente con el resto: `\emph{Taxi and Limousine Commission}` (`Cap_2:1072`) y `\emph{space-time NetScan}` (`Cap_EA:148`).
- Decisiones de coherencia: si "K-means" (cap. 4 y estado del arte), "nats" y "p-valor" se tratan o no como términos en inglés.

**Párrafos cortos (1–2 oraciones):**
- Cap_2: 209, 271, 407 y 413 (conviene fusionarlos), 420, 452, 610, 816, 921, 969.
- Cap_3: 17, 213, 221, 373, 542, 551, 655, 672, 757, 767, 1250, 1279.
- Cap_Estadistica: 169.
- Cap_EA: 188, 247.
- Cap_1: 10.
- Cap_4: ninguno.

**Ortografía:**
- "sub-bloques" → "subbloques" (`Cap_3:940`, `Cap_Estadistica:224`).
- "Consideraciones Finales" → "Consideraciones finales" (`Cap_EA:256`, `Cap_3:1362`).
- "Sea N=…, α=… y un bloque" → "Sean" (`Cap_3:1167`).
- "post-selección" → "después de la selección" (`Cap_EA:242, 284`).
- "en el espacio espacio-temporal" (`Cap_EA:165`).
- Redundancia en `Cap_Estadistica:370`.
- "El restante de este documento" → "El resto" (`Cap_1:180`).
