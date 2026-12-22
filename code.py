import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Load the data
data = pd.read_csv("electricity_by_continent.csv")
continents = data["Continent"].unique()

# 2. Fit one linear regression per continent: year -> electricity demand (TWh)
results = []
plt.figure(figsize=(9, 5))

for continent in continents:
    subset = data[data["Continent"] == continent]
    X = subset[["Year"]]
    y = subset["Electricity Demand (TWh)"]

    model = LinearRegression()
    model.fit(X, y)

    prediction_2030 = model.predict(pd.DataFrame({"Year": [2030]}))[0]
    results.append({
        "Continent": continent,
        "Demand 2024 (TWh)": round(y.iloc[-1]),
        "Growth per year (TWh)": round(model.coef_[0], 1),
        "Predicted 2030 (TWh)": round(prediction_2030),
        "R squared": round(model.score(X, y), 3),
    })

    # 3. Plot the actual data and the fitted line up to 2030
    line = plt.plot(subset["Year"], y, "o", markersize=3, label=continent)
    years = pd.DataFrame({"Year": range(2000, 2031)})
    plt.plot(years["Year"], model.predict(years), "-", color=line[0].get_color())

# 4. Show and save the results
table = pd.DataFrame(results).sort_values("Predicted 2030 (TWh)", ascending=False)
print(table.to_string(index=False))
table.to_csv("results.csv", index=False)

plt.title("Electricity demand by continent, 2000-2024, with linear trend to 2030")
plt.xlabel("Year")
plt.ylabel("Electricity demand (TWh)")
plt.legend()
plt.tight_layout()
plt.savefig("electricity_demand_by_continent.png", dpi=150)
plt.show()