# Laboratorio de regresión - 4

|                |   |
:----------------|---|
| **Nombre**     |Santiago Alvarez Tostado Estrada   |
| **Fecha**     8 de febrero 2026 |   |
| **Expediente**756856 |   |

## Modelos penalizados

Hasta ahora la función de costo que usamos para decidir qué tan bueno es nuestro modelo al momento de ajustar es:

$$ \text{RSS} = \sum_{i=1}^n e_i^2 = \sum_{i=1}^n (y_i - \hat{y_i})^2 $$

Dado que los errores obtenidos son una combinación de sesgo y varianza, puede ser que se sesgue un parámetro para minimizar el error. Esto significa que el modelo puede decidir que la salida no sea una combinación de los factores, sino una fuerte predilección sobre uno de los factores solamente. 

E.g. se quiere ajustar un modelo

$$ \hat{z} = \hat{\beta_0} + \hat{\beta_1} x + \hat{\beta_2} y $$

Se ajusta el modelo y se decide que la mejor decisión es $\hat{\beta_1} = 10000$ y $\hat{\beta_2}=50$. Considera limitaciones de problemas reales:
- Quizás los parámetros son ajustes de maquinaria que se deben realizar para conseguir el mejor producto posible, y que $10000$ sea imposible de asignar.
- Quizás los datos actuales están sesgados y sólo hacen parecer que uno de los factores importa más que el otro.

Una de las formas en las que se puede mitigar este problema es penalizando a los parámetros del modelo, cambiando la función de costo:

$$ \text{RSS}_{L2} = \sum_{i=1}^n e_i^2  + \lambda \sum_{j=1}^p \hat{\beta_j}^2 $$

El *L2* significa que se está agregando una penalización de segundo orden. Lo que hace esta penalización es que los factores ahora sólo tendrán permitido crecer si hay una reducción al menos proporcional en el error (sacrificamos sesgo, pero reducimos la varianza).

Asimismo, existe la penalización *L1*

$$ \text{RSS}_{L1} = \sum_{i=1}^n e_i^2  + \lambda \sum_{j=1}^p |\hat{\beta_j}| $$

A las penalizaciones *L2* y *L1* se les conoce también como Ridge y Lasso, respectivamente.

Para realizar una regresión con penalización de Ridge o de Lasso usamos el objeto `Ridge(alpha=?)` o `Lasso(alpha=?)` en lugar de `LinearRegression()` de `sklearn`.

Utiliza el dataset de publicidad (Advertising.csv) y realiza 3 regresiones múltiples:

$$ \text{sales} = \beta_0 + \beta_1 (\text{TV}) + \beta_2 (\text{radio}) + \beta_3 (\text{newspaper}) + \epsilon $$

1. Sin penalización
2. Con penalización L2
3. Con penalización L1

¿Qué puedes observar al ajustar los valores de `alpha`? 

Compara los resultados de los coeficientes utilizando valores diferentes de $\alpha$ y los $R^2$ resultantes.




```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
```


```python
Adv=pd.read_csv(r"C:\LAB3\3\DATA\Advertising.csv")

```


```python
Adv.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Unnamed: 0</th>
      <th>TV</th>
      <th>radio</th>
      <th>newspaper</th>
      <th>sales</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>230.1</td>
      <td>37.8</td>
      <td>69.2</td>
      <td>22.1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>44.5</td>
      <td>39.3</td>
      <td>45.1</td>
      <td>10.4</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>17.2</td>
      <td>45.9</td>
      <td>69.3</td>
      <td>9.3</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>151.5</td>
      <td>41.3</td>
      <td>58.5</td>
      <td>18.5</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>180.8</td>
      <td>10.8</td>
      <td>58.4</td>
      <td>12.9</td>
    </tr>
  </tbody>
</table>
</div>




```python
X = Adv[['TV', 'radio', 'newspaper']]
y = Adv['sales']

X_scaled = X.copy()

for col in X.columns:
    mean = X[col].mean()
    std = X[col].std()
    X_scaled[col] = (X[col] - mean) / std

X_scaled.describe()


```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>TV</th>
      <th>radio</th>
      <th>newspaper</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>2.000000e+02</td>
      <td>2.000000e+02</td>
      <td>2.000000e+02</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>1.221245e-16</td>
      <td>-4.263256e-16</td>
      <td>2.486900e-16</td>
    </tr>
    <tr>
      <th>std</th>
      <td>1.000000e+00</td>
      <td>1.000000e+00</td>
      <td>1.000000e+00</td>
    </tr>
    <tr>
      <th>min</th>
      <td>-1.704546e+00</td>
      <td>-1.566936e+00</td>
      <td>-1.389161e+00</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>-8.464055e-01</td>
      <td>-8.950745e-01</td>
      <td>-8.174990e-01</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>3.153601e-02</td>
      <td>-2.451705e-02</td>
      <td>-2.205833e-01</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>8.360974e-01</td>
      <td>8.931886e-01</td>
      <td>6.679027e-01</td>
    </tr>
    <tr>
      <th>max</th>
      <td>1.739664e+00</td>
      <td>1.773849e+00</td>
      <td>3.831556e+00</td>
    </tr>
  </tbody>
</table>
</div>




```python
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

```


```python
model_ols = LinearRegression()
model_ols.fit(X_train, y_train)

print("===== OLS (sin penalización) =====")
print("Intercepto:", model_ols.intercept_)
print("Coeficientes:")
print("TV:", model_ols.coef_[0])
print("Radio:", model_ols.coef_[1])
print("Newspaper:", model_ols.coef_[2])

y_pred = model_ols.predict(X_test)
print("R2:", r2_score(y_test, y_pred))

```

    ===== OLS (sin penalización) =====
    Intercepto: 14.042004239811021
    Coeficientes:
    TV: 3.840218563010982
    Radio: 2.8089428672926813
    Newspaper: 0.06013326233244343
    R2: 0.899438024100912
    


```python
alphas = [0.01, 0.1, 1, 10, 100]

print("\n===== RIDGE (L2) =====")

for a in alphas:
    model_ridge = Ridge(alpha=a)
    model_ridge.fit(X_train, y_train)
    
    coef = model_ridge.coef_
    y_pred = model_ridge.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    
    print("\nalpha =", a)
    print("TV:", coef[0], " | Radio:", coef[1], " | Newspaper:", coef[2])
    print("R2:", r2)

```

    
    ===== RIDGE (L2) =====
    
    alpha = 0.01
    TV: 3.83997791978379  | Radio: 2.8087485641557177  | Newspaper: 0.06021428025234209
    R2: 0.8994316688282997
    
    alpha = 0.1
    TV: 3.837813480249507  | Radio: 2.80700128882004  | Newspaper: 0.06094228717830671
    R2: 0.8993742319175156
    
    alpha = 1
    TV: 3.8163018719424553  | Radio: 2.7896710069945434  | Newspaper: 0.0681094718885764
    R2: 0.898776512641748
    
    alpha = 10
    TV: 3.613696388196476  | Radio: 2.6293795914142324  | Newspaper: 0.12974363254021024
    R2: 0.8907815356839021
    
    alpha = 100
    TV: 2.3602041994738903  | Radio: 1.7117909009643413  | Newspaper: 0.31637160435856726
    R2: 0.7491659910395981
    


```python
alphas = [0.001, 0.01, 0.1, 1, 10]

print("\n===== LASSO (L1) =====")

for a in alphas:
    model_lasso = Lasso(alpha=a)
    model_lasso.fit(X_train, y_train)
    
    coef = model_lasso.coef_
    y_pred = model_lasso.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    
    print("\nalpha =", a)
    print("TV:", coef[0], " | Radio:", coef[1], " | Newspaper:", coef[2])
    print("R2:", r2)

```

    
    ===== LASSO (L1) =====
    
    alpha = 0.001
    TV: 3.8392252528020934  | Radio: 2.8083095644005223  | Newspaper: 0.059261610900464036
    R2: 0.8994409194165652
    
    alpha = 0.01
    TV: 3.8303000953511623  | Radio: 2.802563121908311  | Newspaper: 0.05143581464948576
    R2: 0.8994574721120392
    
    alpha = 0.1
    TV: 3.7412761214650176  | Radio: 2.7348557003951806  | Newspaper: 0.0
    R2: 0.8982678067823955
    
    alpha = 1
    TV: 2.8517333177500324  | Radio: 1.8713525707549161  | Newspaper: 0.0
    R2: 0.8156670522999716
    
    alpha = 10
    TV: 0.0  | Radio: 0.0  | Newspaper: 0.0
    R2: -0.004757260886999015
    

## Análisis de regresión penalizada (OLS, Ridge y Lasso)

Para evaluar el efecto de la regularización, se ajustaron tres modelos de regresión múltiple usando las variables **TV, radio y newspaper** para predecir **sales**.  
Previamente, las variables explicativas fueron estandarizadas manualmente mediante ciclos, logrando media cercana a 0 y desviación estándar cercana a 1.

### 1. Regresión lineal múltiple (OLS)
El modelo sin penalización presenta los coeficientes originales y el mayor valor de \(R^2\), lo que indica un buen ajuste a los datos. Sin embargo, este modelo puede ser más sensible al sobreajuste, ya que no restringe el tamaño de los coeficientes.

### 2. Ridge (penalización L2)
Al aplicar Ridge y aumentar el parámetro \(\alpha\), se observa que:
- Los coeficientes disminuyen progresivamente en magnitud.
- Ninguna variable es eliminada del modelo.
- El valor de \(R^2\) disminuye ligeramente conforme aumenta \(\alpha\).

Esto muestra que Ridge reduce la complejidad del modelo sin eliminar variables, controlando la varianza.

### 3. Lasso (penalización L1)
En el modelo Lasso, al incrementar \(\alpha\):
- Algunos coeficientes se reducen hasta cero, especialmente el de la variable *newspaper*.
- El modelo realiza selección automática de variables.
- El valor de \(R^2\) disminuye más rápidamente que en Ridge.

Esto indica que Lasso no solo regulariza el modelo, sino que también identifica las variables más relevantes.

### Conclusión
Los modelos penalizados permiten controlar la complejidad del modelo y reducir el sobreajuste.  
Ridge es útil cuando todas las variables aportan información, mientras que Lasso es adecuado cuando se busca selección de variables.  
En este caso, las variables **TV** y **radio** resultan las más importantes para explicar las ventas, mientras que **newspaper** tiene menor impacto.



```python

```
