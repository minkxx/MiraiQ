export const NAMES: Record<string, string> = {
	gbr: "Gradient Boosting",
	ridge: "Ridge Regression",
	random_forest: "Random Forest",
	hist_gbr: "Histogram Gradient Boosting",
	extra_trees: "Extra Trees",
	elastic_net: "Elastic Net",
	catboost: "CatBoost",
	lightgbm: "LightGBM",
	xgboost: "XGBoost",
};
export const name = (id: string) =>
	id === "auto" ? "Auto" : (NAMES[id] ?? id);
