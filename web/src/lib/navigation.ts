import * as React from "react";
// Route lives in the hash: #/<username>/<mode>/<referenceId>
export function useRoute() {
	const [hash, setHash] = React.useState(location.hash);
	React.useEffect(() => {
		const sync = () => setHash(location.hash);
		addEventListener("hashchange", sync);
		return () => removeEventListener("hashchange", sync);
	}, []);
	const [, user = "", mode = "for-you", ref, detail] = hash.split("/");
	return {
		user: decodeURIComponent(user),
		mode,
		ref: Number(ref) || undefined,
		detail: Number(detail) || undefined,
	};
}

// True when the open detail view added its own history entry.
let openedHere = false;
export const show = (id: number) => {
	const [, user, mode = "for-you", ref = "0"] = location.hash.split("/");
	openedHere = true;
	location.hash = `/${user}/${mode}/${ref}/${id}`;
};

export const go = (user: string, mode = "for-you", ref?: number) => {
	window.scrollTo(0, 0);
	location.hash = `/${encodeURIComponent(user)}/${mode}${ref ? `/${ref}` : ""}`;
};

export function closeDetail(user: string, mode: string, refId?: number) {
	if (openedHere) history.back();
	else go(user, mode, refId);
	openedHere = false;
}
