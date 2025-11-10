# arima


import math
import pandas as pd
import numpy as np
import statistics
from scipy import stats
from scipy import signal
import matplotlib.pyplot as plt
import plotly.graph_objects as go

import warnings
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.simplefilter('ignore', ConvergenceWarning)
warnings.filterwarnings('ignore')

#Ruido blanco
fechas = pd.date_range(start = "1970-01-01", periods = 50, freq = 'YS').tolist()
ts = pd.Series(np.random.randint(500, 1000, 50), index = fechas)

ts.plot()
plt.show()

from statsmodels.graphics.tsaplots import plot_acf

plot_acf(ts)
plt.show()

#Procesos Autoregresivos Simulados tipo AR(p)
#orden1
AR = pd.read_csv("../../../datos/AR1.csv", decimal = ".", header = 0)
AR_ts = pd.Series(AR.x.values)

AR_ts.plot()
plt.show()

from statsmodels.graphics.tsaplots import plot_acf


plot_acf(AR_ts)


plt.show()

from statsmodels.graphics.tsaplots import plot_pacf

plot_pacf(AR_ts)
plt.show()

#orden 2

AR = pd.read_csv("../../../datos/AR2.csv", decimal = ".", header = 0)
AR_ts = pd.Series(AR.x.values)


AR_ts.plot()
plt.show()

from statsmodels.graphics.tsaplots import plot_acf

plot_acf(AR_ts)
plt.show()

from statsmodels.graphics.tsaplots import plot_pacf

plot_pacf(AR_ts)
plt.show()
#ejemplo 
LakeHuron = pd.read_csv("../../../datos/LakeHuron.csv", delimiter = ',', decimal = ".", header = 0)
fechas = pd.date_range(start = "1875-01-01", periods = len(LakeHuron), freq = 'AS')
LakeHuron_ts = pd.Series(LakeHuron.x.values, index = fechas)
LakeHuron_ts

1875-01-01    580.38
1876-01-01    581.86
1877-01-01    580.97
1878-01-01    580.80
1879-01-01    579.79
               ...  
1968-01-01    578.52
1969-01-01    579.74
1970-01-01    579.31
1971-01-01    579.89
1972-01-01    579.96
Freq: YS-JAN, Length: 98, dtype: float64


from statsmodels.graphics.tsaplots import plot_acf

plot_acf(LakeHuron_ts)
plt.show()

from statsmodels.graphics.tsaplots import plot_pacf

plot_pacf(LakeHuron_ts)
plt.show()

#Procesos Autoregresivos Simulados tipo ARMA(p,q)

#orden 1 ARMA (1,1)

ARMA = pd.read_csv("../../../datos/ARMA1.csv", decimal = ".", header = 0)
ARMA_ts = pd.Series(ARMA.x.values)#·

ARMA_ts.plot()
plt.show()

plot_acf(ARMA_ts)
plt.show()

plot_pacf(ARMA_ts)
plt.show()

#orden 2  ARMA (2,2)



ARMA = pd.read_csv("../../../datos/ARMA2.csv", decimal = ".", header = 0)
ARMA_ts = pd.Series(ARMA.x.values)

ARMA_ts.plot()
plt.show()

plot_acf(ARMA_ts)
plt.show()

plot_pacf(ARMA_ts)
plt.show()

#Procesos ARIMA(p, d, q)
#Para este ejemplo utilizaremos la tabla de datos de LakeHuron, la cual trata sobre las mediciones anuales del nivel, en pies, del lago Hurón 1875–1972.



LakeHuron_ts.plot()
plt.show()


#Procesos de Media Móvil Simulados tipo MA(q)
#primer orden
MA = pd.read_csv("../../../datos/MA1.csv", decimal = ".", header = 0)
MA_ts = pd.Series(MA.x.values)

MA_ts.plot()
plt.show()



from statsmodels.graphics.tsaplots import plot_acf

plot_acf(MA_ts)
plt.show()

from statsmodels.graphics.tsaplots import plot_pacf

plot_pacf(MA_ts)
plt.show()
#segundo orgen MA(2)

MA = pd.read_csv("../../../datos/MA2.csv", decimal = ".", header = 0)
MA_ts = pd.Series(MA.x.values)

MA_ts.plot()
plt.show()



from statsmodels.graphics.tsaplots import plot_acf

plot_acf(MA_ts)
plt.show()

from statsmodels.graphics.tsaplots import plot_pacf

plot_pacf(MA_ts)
plt.show()


LakeHuron = pd.read_csv("../../../datos/LakeHuron.csv", delimiter = ',', decimal = ".", header = 0)
fechas = pd.date_range(start = "1875-01-01", periods = len(LakeHuron), freq = 'AS')
LakeHuron_ts = pd.Series(LakeHuron.x.values, index = fechas)
LakeHuron_ts
#Procesos ARIMA(p, d, q)
#Para este ejemplo utilizaremos la tabla de datos de LakeHuron, la cual trata sobre las mediciones anuales del nivel, en pies, del lago Hurón 1875–1972.


#Partimos en tablas de entrenamiento y pruebas.

LakeHuron_train = LakeHuron_ts.head(-10)
LakeHuron_test  = LakeHuron_ts.tail(10)

#Análsis de la serie.

plot_acf(LakeHuron_train)
plt.show()

plot_pacf(LakeHuron_train)
plt.show()

#Generación del modelo

from statsmodels.tsa.api import SARIMAX

modelo     = SARIMAX(LakeHuron_train, order = [2, 0, 3])
modelo_fit = modelo.fit(disp = False)

pred_arima = modelo_fit.forecast(len(LakeHuron_test))
pred_arima


#Generación del modelo por fuerza bruta
#Para aplicar fuerza bruta debemos utilizar las siguientes clases:

class ARIMA_Prediccion(Prediccion):
  def __init__(self, modelo, p, d, q):
    super().__init__(modelo)
    self.__p = p
    self.__d = d
    self.__q = q
  
  @property
  def p(self):
    return self.__p
  
  @property
  def d(self):
    return self.__d
  
  @property
  def q(self):
    return self.__q
  
  def forecast(self, steps = 1):
    res = self.modelo.forecast(steps)
    return(res)

class ARIMA_calibrado(Modelo):
  def __init__(self, ts, test):
    super().__init__(ts)
    self.__test = test
  
  @property
  def test(self):
    return self.__test  
  
  @test.setter
  def test(self, test):
    if(isinstance(test, pd.core.series.Series)):
      if(test.index.freqstr != None):
        self.__test = test
      else:
        warnings.warn('ERROR: No se indica la frecuencia de la serie de tiempo.')
    else:
      warnings.warn('ERROR: El parámetro ts no es una instancia de serie de tiempo.')
  
  def fit(self, ar = [0, 1, 2]):
    res, res_p, res_d, res_q = (None, 0, 0, 0)
    error = float("inf")
    for p in ar:
      for d in ar:
        for q in ar:
          try:
            with warnings.catch_warnings():
              warnings.simplefilter("ignore")
              modelo    = SARIMAX(self.ts, order = [p, d, q])
              model_fit = modelo.fit(disp = False)
            pred      = model_fit.forecast(len(self.test))
            mse       = sum((pred - self.test)**2)
            if mse < error:
              res_p = p
              res_d = d
              res_q = q
              error = mse
              res   = model_fit
          except:
            modelo = None
    return(ARIMA_Prediccion(res, res_p, res_d, res_q))


#A la función debemos pasarle la tabla de entrenamiento y la tabla de pruebas. También podemos modificar los valores a probar para el parámetro order (p, d, q), aunque esto es opcional. Los #valores por defecto para order son (0, 1, 2). Tener en cuenta que la función prueba con todas las combinaciones de los valores que les demos, por ejemplo para (0, 1, 2) va a probar con (0, 0, 0), #(0, 0, 1), …, (2, 2, 2).

modelo_calibrado     = ARIMA_calibrado(LakeHuron_train, LakeHuron_test)
modelo_calibrado_fit = modelo_calibrado.fit()

print("ARIMA (" + str(modelo_calibrado_fit.p) + ", " + str(modelo_calibrado_fit.d) +
      ", " + str(modelo_calibrado_fit.q) + ")")

pred_arima_calibrado = modelo_calibrado_fit.forecast(len(LakeHuron_test))
pred_arima_calibrado

#Gráfico de las predicciones

series  = [LakeHuron_train, LakeHuron_test, pred_arima, pred_arima_calibrado]
nombres = ["Entrenamiento", "Prueba", "ARIMA", "ARIMA Calibrado"]

fig = go.Figure()
for i in range(len(series)):
  no_plot = fig.add_trace(
    go.Scatter(x = series[i].index.tolist(), y = series[i].values.tolist(),
               mode = 'lines+markers', name = nombres[i])
  )

no_plot = fig.update_xaxes(rangeslider_visible=True)
fig.show()

#Procesos ARIMA(p, d, q) (P, D, Q)_s
#Para este ejemplo utilizaremos la tabla de datos de LakeHuron, la cual trata sobre las mediciones anuales del nivel, en pies, del lago Hurón 1875–1972.

LakeHuron = pd.read_csv("../../../datos/LakeHuron.csv", delimiter = ',', decimal = ".", header = 0)
fechas = pd.date_range(start = "1875-01-01", periods = len(LakeHuron), freq = 'AS')
LakeHuron_ts = pd.Series(LakeHuron.x.values, index = fechas)
LakeHuron_ts


#Partimos en tablas de entrenamiento y pruebas.

LakeHuron_train = LakeHuron_ts.head(-10)
LakeHuron_test  = LakeHuron_ts.tail(10)

#Análsis de la serie.

plot_acf(LakeHuron_train)
plt.show()

plot_pacf(LakeHuron_train)
plt.show()

#Periodos más importantes

#Calculamos el periodograma con la clase Periodograma.

p_ts = Periodograma(LakeHuron_train)

#Tomamos de las frecuencias las mejores posiciones. El valor 1 no se toma en cuenta pues es toda la serie.

p_ts.mejor_freq(best=3)

a
#Finalmente obtenemos los periodos más importantes.

p_ts.mejor_periodos(best=3)

#plot

p_ts.plot_periodograma(best=3)

#Generación del modelo por fuerza bruta
#Para aplicar fuerza bruta debemos utilizar las siguientes clases:

from statsmodels.tsa.api import SARIMAX

class SARIMA_Prediccion(Prediccion):
  def __init__(self, modelo, p, d, q, P, D, Q, S):
    super().__init__(modelo)
    self.__p = p
    self.__d = d
    self.__q = q
    self.__P = P
    self.__D = D
    self.__Q = Q
    self.__S = S
  
  @property
  def p(self):
    return self.__p
  
  @property
  def d(self):
    return self.__d
  
  @property
  def q(self):
    return self.__q
  
  @property
  def P(self):
    return self.__P
  
  @property
  def D(self):
    return self.__D
  
  @property
  def Q(self):
    return self.__Q
  
  @property
  def S(self):
    return self.__S
  
  def forecast(self, steps = 1):
    res = self.modelo.forecast(steps)
    return(res)
  
class SARIMA_calibrado(Modelo):
  def __init__(self, ts, test):
    super().__init__(ts)
    self.__test = test
  
  @property
  def test(self):
    return self.__test  
  
  @test.setter
  def test(self, test):
    if(isinstance(test, pd.core.series.Series)):
      if(test.index.freqstr != None):
        self.__test = test
      else:
        warnings.warn('ERROR: No se indica la frecuencia de la serie de tiempo.')
    else:
      warnings.warn('ERROR: El parámetro ts no es una instancia de serie de tiempo.')
  
  def fit(self, ar = [0, 1, 2], es = [0, 1], S = None):
    if S is None:
      warnings.warn('ERROR: No se indica el periodo a utilizar (S).')
      return(None)
    res, res_p, res_d, res_q, res_P, res_D, res_Q = (None, 0, 0, 0, 0, 0, 0)
    error = float("inf")
    for p in ar:
      for d in ar:
        for q in ar:
          for P in es:
            for D in es:
              for Q in es:
                try:
                  with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    modelo    = SARIMAX(self.ts, order = [p, d, q], seasonal_order = [P, D, Q, S])
                    model_fit = modelo.fit(disp = False)
                  pred      = model_fit.forecast(len(self.test))
                  mse       = sum((pred - self.test)**2)
                  if mse < error:
                    res_p = p
                    res_d = d
                    res_q = q
                    res_P = P
                    res_D = D
                    res_Q = Q
                    error = mse
                    res = model_fit
                except:
                  modelo = None
    return(SARIMA_Prediccion(res, res_p, res_d, res_q, res_P, res_D, res_Q, S))

#A la función debemos pasarle la tabla de entrenamiento y la tabla de pruebas. También podemos modificar los valores a probar para el parámetro order (p, d, q) y seasonal_order (P, D, Q), aunque #esto es opcional. El valor del periodo si debe indicarse el cual puede ser el valor obtenido en el periodorama. Los valores por defecto para order son (0, 1, 2) y para seasonal_order (0, 1). #Tener en cuenta que la función prueba con todas las combinaciones de los valores que les demos, por ejemplo para (0, 1, 2) va a probar con (0, 0, 0), (0, 0, 1), …, (2, 2, 2).

modelo_calibrado     = SARIMA_calibrado(LakeHuron_train, LakeHuron_test)
modelo_calibrado_fit = modelo_calibrado.fit(S = 30)

print("ARIMA (" + str(modelo_calibrado_fit.p) + ", " + str(modelo_calibrado_fit.d) +
      ", " + str(modelo_calibrado_fit.q) + ") (" + str(modelo_calibrado_fit.P) + 
      ", " + str(modelo_calibrado_fit.D) + ", " + str(modelo_calibrado_fit.Q) +
      ") [" + str(modelo_calibrado_fit.S) + "]")


pred_arima_calibrado = modelo_calibrado_fit.forecast(len(LakeHuron_test))
pred_arima_calibrado

#Gráfico de las predicciones

series  = [LakeHuron_train, LakeHuron_test, pred_arima, pred_arima_calibrado]
nombres = ["Entrenamiento", "Prueba", "ARIMA", "ARIMA Calibrado"]

fig = go.Figure()
for i in range(len(series)):
  no_plot = fig.add_trace(
    go.Scatter(x = series[i].index.tolist(), y = series[i].values.tolist(),
               mode = 'lines+markers', name = nombres[i])
  )

no_plot = fig.update_xaxes(rangeslider_visible=True)
fig.show()


#AUTO ARIMA
#Para seleccionar los mejores parámetros podemos encontrarlos de 2 maneras, mediante fuerza bruta como en los ejemplos anteriores y también con la función AutoARIMA del paquete statsforecast.


LakeHuron = pd.read_csv("../../../datos/LakeHuron.csv", delimiter = ',', decimal = ".", header = 0)
fechas = pd.date_range(start = "1875-01-01", periods = len(LakeHuron), freq = 'AS')
LakeHuron_ts = pd.Series(LakeHuron.x.values, index = fechas)
LakeHuron_ts

#Partimos en tablas de entrenamiento y pruebas.

LakeHuron_train = LakeHuron_ts.head(-10)
LakeHuron_test  = LakeHuron_ts.tail(10)


#Periodos más importantes

#Calculamos el periodograma con la clase Periodograma.

p_ts = Periodograma(LakeHuron_train)

#Tomamos de las frecuencias las mejores posiciones. El valor 1 no se toma en cuenta pues es toda la serie.

p_ts.mejor_freq(best=3)


#Finalmente obtenemos los periodos más importantes.

p_ts.mejor_periodos(best=3)

#plot

p_ts.plot_periodograma(best=3)

#AutoARIMA

from statsforecast.models import AutoARIMA
from statsforecast.arima import arima_string

modelo = AutoARIMA(season_length = 30)
modelo.fit(LakeHuron_train)



#arima_string(modelo.model_)


#Observar que recomienda utilizar (0, 1, 0) sin estacionalidad. Observar que el parámetro seasonal_order tiene valores de 0 para P, D, y Q lo que significa que no recomienda utilizar la #estacionalidad ni el periodo, la función si puede recomendar estos valores solo que con estos datos no fue el caso, ya que según la función es mejor sin estos parámetros.

modelo     = SARIMAX(LakeHuron_train, order = [0, 1, 0])
modelo_fit = modelo.fit(disp = False)

#Generación de la predicción

pred_arima = modelo_fit.forecast(len(LakeHuron_test))
pred_arima

#Gráfico de la predicción

fig = go.Figure()
no_plot = fig.add_trace(
  go.Scatter(x = LakeHuron_train.index.tolist(), y = LakeHuron_train.values.tolist(),
             mode = 'lines+markers', name = "Entrenamiento")
)
no_plot = fig.add_trace(
  go.Scatter(x = LakeHuron_test.index.tolist(), y = LakeHuron_test.values.tolist(),
             mode = 'lines+markers', name = "Prueba")
)
no_plot = fig.add_trace(
  go.Scatter(x = pred_arima.index.tolist(), y = pred_arima.values.tolist(),
             mode = 'lines+markers', name = "Predicción")
)

no_plot = fig.update_xaxes(rangeslider_visible=True)
fig.show()

#El archivo “beer.csv” tiene las ventas mensuales de la producción de cerveza en Australia desde enero de 1956 hasta agosto de 1995. 

#Carga de Datos

beer = pd.read_csv("../../../datos/beer.csv", delimiter = ';', decimal = ",", header = 0)
beer

 #Conversión a Serie de Tiempo

fechas = pd.date_range(start = "1956-01-01", end = "1995-08-01", freq = 'MS')
beer_ts = pd.Series(beer.beer.values, index = fechas)
beer_ts

# Partimos la serie en train y test

beer_train = beer_ts.head((len(beer_ts) - 10))
beer_test  = beer_ts.tail(10)

# Normalidad de la serie

import seaborn as sns

promedio, desviacion = stats.norm.fit(np.diff(beer_ts))

r = plt.hist(np.diff(beer_ts), bins = 25, alpha = 0.6, color = 'black',
         edgecolor = 'white', density = True)

xmin, xmax = plt.xlim()
x = np.linspace(xmin, xmax, 100)
p = stats.norm.pdf(x, promedio, desviacion)
plt.plot(x, p, 'pink', linewidth = 3, label = 'Normalidad')
plt.ylabel('Densidad', size = 14)
plt.legend(framealpha=1, frameon=True);

plt.show()

res = stats.shapiro(np.diff(beer_ts))
res[1]

#Conclusión: El test nos da un valor de p <= 0.05 (p-value <= 0.05) por lo que existe evidencia estadística para rechazar H0. Es decir, podemos afirmar que la “serie” NO sigue una distribución #normal. 

# Descomposición de la serie

from statsmodels.tsa.seasonal import seasonal_decompose

r = seasonal_decompose(beer_ts, model = 'additive')
r.plot()
plt.show()

 #Periodos más importantes

#Calculamos el periodograma con la clase Periodograma.

p_ts = Periodograma(beer_train)

#Tomamos de las frecuencias las mejores posiciones. El valor 1 no se toma en cuenta pues es toda la serie.

p_ts.mejor_freq(best=3)


#Finalmente obtenemos los periodos más importantes.

p_ts.mejor_periodos(best=3)

#plot

p_ts.plot_periodograma(best=3)
#plotly

fig = p_ts.plotly_periodograma(best=3)
fig.show()


#Holt-Winters

modelo = ExponentialSmoothing(beer_train, trend = 'add', seasonal = 'add')
modelo_fit = modelo.fit()
pred = modelo_fit.forecast(10)
pred

#Holt-Winters Calibrado

modelo_calibrado     = HW_calibrado(beer_train, beer_test)
modelo_calibrado_fit = modelo_calibrado.fit(0.1)
print("Holt-Winters (" + str(modelo_calibrado_fit.alpha) + ", " + 
      str(modelo_calibrado_fit.beta) + ", " + str(modelo_calibrado_fit.gamma) + ")")



pred_calibrado = modelo_calibrado_fit.forecast(10)
pred_calibrado


#ARIMA 

modelo = AutoARIMA(season_length = 12)
modelo.fit(beer_train)

arima_string(modelo.model_)

modelo     = SARIMAX(beer_train, order=(1, 1, 2), seasonal_order=(2, 1, 2, 12))
modelo_fit = modelo.fit(S = 12)
pred_arima = modelo_fit.forecast(10)
pred_arima

# ARIMA Calibrado

modelo_calibrado     = SARIMA_calibrado(beer_train, beer_test)
modelo_calibrado_fit = modelo_calibrado.fit(S = 12)
print("ARIMA (" + str(modelo_calibrado_fit.p) + ", " + str(modelo_calibrado_fit.d) +
      ", " + str(modelo_calibrado_fit.q) + ") (" + str(modelo_calibrado_fit.P) + 
      ", " + str(modelo_calibrado_fit.D) + ", " + str(modelo_calibrado_fit.Q) +
      ") [" + str(modelo_calibrado_fit.S) + "]")

pred_arima_calibrado = modelo_calibrado_fit.forecast(10)
pred_arima_calibrado
# Graficamos las predicciones

series  = [beer_train, beer_test, pred, pred_calibrado, pred_arima, pred_arima_calibrado]
nombres = ["Entrenamiento", "Prueba", "Holt-Winters", "Holt-Winters Calibrado", "ARIMA", "ARIMA Calibrado"]

fig = go.Figure()
for i in range(len(series)):
  no_plot = fig.add_trace(
    go.Scatter(x = series[i].index.tolist(), y = series[i].values.tolist(),
               mode = 'lines+markers', name = nombres[i])
  )

no_plot = fig.update_xaxes(rangeslider_visible=True)
fig.show()

errores = ts_error([pred, pred_calibrado, pred_arima, pred_arima_calibrado], beer_test, ["Holt-Winters", "Holt-Winters Calibrado", "ARIMA", "ARIMA Calibrado"])
errores.df_errores()

fig = errores.plotly_errores()
fig.show()


metodo_hw = ExponentialSmoothing(beer_ts, trend = 'add', seasonal = 'add')
pred_hw   = metodo_hw.fit(smoothing_level = 0.8, smoothing_slope = 0, smoothing_seasonal = 0.4).forecast(6)
pred_hw

fig = go.Figure()
no_plot = fig.add_trace(
  go.Scatter(x = beer_ts.index.tolist(), y = beer_ts.values.tolist(), 
             mode = 'lines+markers', name = "Original")
)
no_plot = fig.add_trace(
  go.Scatter(x = pred_hw.index.tolist(), y = pred_hw.values.tolist(), 
             mode = 'lines+markers', name = "Predicción")
)

no_plot = fig.update_xaxes(rangeslider_visible=True)
fig.show()


#ejemplo 2 

#Para este utilizaremos el archivo “AMZN.csv” la cual contiene los movimientos diarios de las acciones de Amazon desde el 01 de Abril del 2016 hasta el 27 de julio del 2018. En la tabla se #presenta la información con la que abrió y cerró la acción en ese día, entre otra información como el mayor y menor valor alcanzado durante ese día. 

amazon = pd.read_csv("../../../datos/AMZN.csv", delimiter = ',', decimal = ".", header = 0)
amazon


 # Corrección de fechas

#Buscamos cuales son las fechas faltantes.

fechas = pd.DatetimeIndex(amazon.index)
amazon["fechas"] = fechas
fecha_inicio = amazon.fechas.to_list()[0]
fecha_final  = amazon.fechas.to_list()[len(amazon.fechas.to_list()) - 1]
total_fechas = pd.date_range(start = fecha_inicio, end = fecha_final, freq = 'B').tolist()
faltan_fechas = [x for x in total_fechas if x not in amazon.fechas.to_list()]
faltan_fechas


#Unimos y ordenamos las fechas faltantes.

amazon = pd.concat([amazon, pd.DataFrame({'fechas': faltan_fechas})], ignore_index = True)
amazon = amazon.sort_values(by = ['fechas'])
amazon.index = amazon['fechas']
amazon
# Realizaremos un suavizado.

amazon_suavizado = amazon.copy()
amazon_suavizado.Open = amazon_suavizado.Open.rolling(5, min_periods = 1, center = True).mean()
amazon_suavizado
#Imputamos el valor del suavizado a la serie original. Vamos a predecir la variable Open, por tanto solo utilizaremos dicha variable.

amazon.loc[faltan_fechas, 'Open'] = amazon_suavizado.loc[faltan_fechas, 'Open']

#Convertimos a serie de tiempo.

#Creamos la serie de tiempo con los datos NO suavizados.

fechas = pd.DatetimeIndex(amazon.index, freq = "B")
amazon_ts = pd.Series(amazon.Open.values, index = fechas)
amazon_ts


# Partimos en Aprendizaje y Pruebas

amazon_train = amazon_ts.head((len(amazon_ts) - 20))
amazon_test  = amazon_ts.tail(20)


import seaborn as sns

promedio, desviacion = stats.norm.fit(np.diff(amazon_ts))

r = plt.hist(np.diff(amazon_ts), bins = 25, alpha = 0.6, color = 'black',
         edgecolor = 'white', density = True)

xmin, xmax = plt.xlim()
x = np.linspace(xmin, xmax, 100)
p = stats.norm.pdf(x, promedio, desviacion)
plt.plot(x, p, 'pink', linewidth = 3, label = 'Normalidad')
plt.ylabel('Densidad', size = 14)
plt.legend(framealpha=1, frameon=True);

plt.show()
res = stats.shapiro(np.diff(amazon_ts))
res[1]

#Conclusión: El test nos da un valor de p <= 0.05 (p-value <= 0.05) por lo que existe evidencia estadística para rechazar H0. Es decir, podemos afirmar que la “serie” NO sigue una distribución #normal. 

# Descomposición de la serie

from statsmodels.tsa.seasonal import seasonal_decompose

r = seasonal_decompose(amazon_ts, model = 'additive')
r.plot()
plt.show()


 #Periodos más importantes

#Calculamos el periodograma con la clase Periodograma.

p_ts = Periodograma(amazon_train)

#Tomamos de las frecuencias las mejores posiciones. El valor 1 no se toma en cuenta pues es toda la serie.

p_ts.mejor_freq(best=3)

#Finalmente obtenemos los periodos más importantes.

p_ts.mejor_periodos(best=3)

#plot

p_ts.plot_periodograma(best=3)

#plotly

fig = p_ts.plotly_periodograma(best=3)
fig.show()

# Holt-Winters

modelo = ExponentialSmoothing(amazon_train, trend = 'add', seasonal = 'add')
modelo_fit = modelo.fit()
pred = modelo_fit.forecast(20)
pred
#Holt-Winters Calibrado

modelo_calibrado     = HW_calibrado(amazon_train, amazon_test)
modelo_calibrado_fit = modelo_calibrado.fit(0.1)
print("Holt-Winters (" + str(modelo_calibrado_fit.alpha) + ", " + 
      str(modelo_calibrado_fit.beta) + ", " + str(modelo_calibrado_fit.gamma) + ")")


pred_calibrado = modelo_calibrado_fit.forecast(20)
pred_calibrado


# ARIMA

modelo = AutoARIMA(season_length = 12)
modelo.fit(amazon_train)

arima_string(modelo.model_)
  '

modelo     = SARIMAX(amazon_train, order=(0, 1, 2), seasonal_order=(0, 0, 1, 12))
modelo_fit = modelo.fit(S = 12)
pred_arima = modelo_fit.forecast(20)
pred_arima

 #ARIMA Calibrado

modelo_calibrado     = SARIMA_calibrado(amazon_train, amazon_test)
modelo_calibrado_fit = modelo_calibrado.fit(S = 12)
print("ARIMA (" + str(modelo_calibrado_fit.p) + ", " + str(modelo_calibrado_fit.d) +
      ", " + str(modelo_calibrado_fit.q) + ") (" + str(modelo_calibrado_fit.P) + 
      ", " + str(modelo_calibrado_fit.D) + ", " + str(modelo_calibrado_fit.Q) +
      ") [" + str(modelo_calibrado_fit.S) + "]")



pred_arima_calibrado = modelo_calibrado_fit.forecast(20)
pred_arima_calibrado


# Graficamos las predicciones

series  = [amazon_train, amazon_test, pred, pred_calibrado, pred_arima, pred_arima_calibrado]
nombres = ["Entrenamiento", "Prueba", "Holt-Winters", "Holt-Winters Calibrado", "ARIMA", "ARIMA Calibrado"]

fig = go.Figure()
for i in range(len(series)):
  no_plot = fig.add_trace(
    go.Scatter(x = series[i].index.tolist(), y = series[i].values.tolist(),
               mode = 'lines+markers', name = nombres[i])
  )

no_plot = fig.update_xaxes(rangeslider_visible=True)
fig.show()

errores = ts_error([pred, pred_calibrado, pred_arima, pred_arima_calibrado], amazon_test, ["Holt-Winters", "Holt-Winters Calibrado", "ARIMA", "ARIMA Calibrado"])
errores.df_errores()

fig = errores.plotly_errores()
fig.show()

# Seleccionamos el mejor modelo y realizamos una nueva predicción utilizando toda la serie de tiempo. En este caso el modelo con el menor error es el del Holt-Winters Calibrado.


metodo_hw = ExponentialSmoothing(amazon_ts, trend = 'add', seasonal = 'add')
pred_hw   = metodo_hw.fit(smoothing_level = 0.4, smoothing_slope = 1, smoothing_seasonal = 0.1).forecast(6)
pred_hw

fig = go.Figure()
no_plot = fig.add_trace(
  go.Scatter(x = amazon_ts.index.tolist(), y = amazon_ts.values.tolist(), 
             mode = 'lines+markers', name = "Original")
)
no_plot = fig.add_trace(
  go.Scatter(x = pred_hw.index.tolist(), y = pred_hw.values.tolist(), 
             mode = 'lines+markers', name = "Predicción")
)

no_plot = fig.update_xaxes(rangeslider_visible=True)
fig.show()



