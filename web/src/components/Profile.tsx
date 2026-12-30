import {
	createContext,
	type ReactNode,
	useContext,
	useEffect,
	useState,
} from "react";
import { type Artwork, profiles } from "@/lib/api";
import { recentUsers } from "@/lib/prefs";

const Pictures = createContext<Record<string, Artwork>>({});
const UpdatePicture = createContext<(art: Artwork) => void>(() => {});
export const useUpdatePicture = () => useContext(UpdatePicture);

export function ProfileProvider({
	user,
	children,
}: {
	user: string;
	children: ReactNode;
}) {
	const [cached, setCached] = useState<Record<string, Artwork>>({});
	const [active, update] = useState<Artwork>();
	useEffect(() => {
		const names = [...new Set([user, ...recentUsers()].filter(Boolean))];
		if (!names.length) return;
		const abort = new AbortController();
		profiles(names, abort.signal)
			.then(setCached)
			.catch(() => {
				/* Initials remain available offline. */
			});
		return () => abort.abort();
	}, [user]);
	return (
		<Pictures.Provider value={active ? { ...cached, [user]: active } : cached}>
			<UpdatePicture.Provider value={update}>{children}</UpdatePicture.Provider>
		</Pictures.Provider>
	);
}

export function Avatar({ user }: { user: string }) {
	const url = useContext(Pictures)[user]?.avatar_url;
	return (
		<span className="avatar">
			{user[0]?.toUpperCase()}
			{url && (
				<img
					key={url}
					alt=""
					referrerPolicy="no-referrer"
					src={url}
					onError={(e) => {
						e.currentTarget.hidden = true;
					}}
				/>
			)}
		</span>
	);
}

export function Identity({
	user,
	subtitle,
}: {
	user: string;
	subtitle?: string;
}) {
	const banner = useContext(Pictures)[user]?.banner_url;
	return (
		<span className="identity">
			{banner && (
				<img
					key={banner}
					className="profile-banner"
					alt=""
					referrerPolicy="no-referrer"
					src={banner}
					onError={(e) => {
						e.currentTarget.hidden = true;
					}}
				/>
			)}
			<Avatar user={user} />
			<span className="identity-text">
				{subtitle && <span>{subtitle}</span>}
				<b>{user}</b>
			</span>
		</span>
	);
}

export function RecentProfiles({
	except,
	onPick,
}: {
	except?: string;
	onPick: (name: string) => void;
}) {
	const users = recentUsers().filter(
		(name) => name.toLowerCase() !== except?.toLowerCase(),
	);
	if (!users.length) return null;
	return (
		<div className="recent-profiles">
			{users.map((name) => (
				<button
					type="button"
					key={name}
					aria-label={`Switch to ${name}`}
					onClick={() => onPick(name)}
				>
					<Identity user={name} />
				</button>
			))}
		</div>
	);
}
