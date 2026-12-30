import {
	ChevronsUpDown,
	Compass,
	Fingerprint,
	FlaskConical,
	Settings2,
} from "lucide-react";
import { motion } from "motion/react";
import { go } from "@/lib/navigation";
import { Avatar } from "./Profile";

export function Brand() {
	return (
		<span className="brand">
			<img alt="" src="/favicon.svg" width="34" height="34" />
			MiraiQ
		</span>
	);
}
const links = [
	["discover", "Discover", Compass],
	["taste", "My taste", Fingerprint],
	["lab", "Model Lab", FlaskConical],
	["settings", "Settings", Settings2],
] as const;

export function Header({ page, user }: { page: string; user: string }) {
	return (
		<header className="mast">
			<div className="wrap">
				<button type="button" onClick={() => go(user)}>
					<Brand />
				</button>
				<nav aria-label="Main">
					{links.map(([key, label, Icon]) => (
						<button
							type="button"
							key={key}
							aria-current={page === key ? "page" : undefined}
							onClick={() => go(user, key === "discover" ? "for-you" : key)}
						>
							<Icon size={18} />
							{label}
							{page === key && (
								<motion.span
									layoutId="nav-line"
									transition={{ type: "spring", bounce: 0.15, duration: 0.35 }}
								/>
							)}
						</button>
					))}
				</nav>
				<button
					type="button"
					className="account"
					aria-label={`Switch profile, current user ${user}`}
					onClick={() => go("")}
				>
					<Avatar user={user} />
					<span className="truncate">{user}</span>
					<ChevronsUpDown size={16} />
				</button>
			</div>
		</header>
	);
}
