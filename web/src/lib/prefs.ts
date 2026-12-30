import { NAMES } from "./models";
export type Prefs = { title: "default" | "romaji" | "native"; dense: boolean };

function load<T>(key: string, fallback: T): T {
	try {
		return JSON.parse(localStorage.getItem(key) ?? "null") ?? fallback;
	} catch {
		return fallback;
	}
}

function save(key: string, value: unknown) {
	try {
		localStorage.setItem(key, JSON.stringify(value));
		return true;
	} catch {
		return false;
	}
}

export const getPrefs = () =>
	load<Prefs>("miraiq:prefs", { title: "default", dense: false });
export const setPrefs = (p: Prefs) => save("miraiq:prefs", p);
export function getListView() {
	try {
		return localStorage.getItem("miraiq:view") === "list";
	} catch {
		return false;
	}
}
export function saveListView(list: boolean) {
	try {
		localStorage.setItem("miraiq:view", list ? "list" : "grid");
		return true;
	} catch {
		return false;
	}
}
export const recentUsers = () => load<string[]>("miraiq:users", []);
export const remember = (user: string) =>
	save(
		"miraiq:users",
		[user, ...recentUsers().filter((u) => u !== user)].slice(0, 5),
	);
const modelKey = (user: string) => `miraiq:model:${user.toLowerCase()}`;
export function getModel(user: string) {
	const id = load<string>(modelKey(user), "auto");
	return Object.hasOwn(NAMES, id) ? id : "auto";
}
export const saveModel = (user: string, model: string) =>
	save(modelKey(user), model);
export const forget = (user: string) => {
	saveModel(user, "auto");
	save(
		"miraiq:users",
		recentUsers().filter((u) => u !== user),
	);
};
