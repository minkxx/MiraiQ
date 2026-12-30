import {
	Bookmark,
	Coffee,
	CopyPlus,
	Dices,
	Gem,
	Orbit,
	Sparkles,
	TrendingUp,
} from "lucide-react";
import { motion } from "motion/react";
import { go } from "@/lib/navigation";

const modes = [
	["for-you", "For you", Sparkles],
	["hidden-gems", "Hidden gems", Gem],
	["different", "Different", Orbit],
	["similar", "Similar", CopyPlus],
	["comfort", "Comfort", Coffee],
	["trending", "Trending", TrendingUp],
	["planning", "Planning", Bookmark],
	["surprise", "Surprise me", Dices],
] as const;

function centerActive(button: HTMLButtonElement | null) {
	const nav = button?.parentElement;
	if (nav && button) {
		nav.scrollLeft =
			button.offsetLeft - (nav.clientWidth - button.offsetWidth) / 2;
	}
}

export function Modes({
	user,
	mode,
	refId,
}: {
	user: string;
	mode: string;
	refId?: number;
}) {
	return (
		<nav className="modes" aria-label="Discovery modes">
			{modes.map(([key, name, Icon]) => (
				<button
					type="button"
					key={key}
					aria-pressed={mode === key}
					ref={mode === key ? centerActive : undefined}
					onClick={() => go(user, key, key === "similar" ? refId : undefined)}
				>
					{key === mode && (
						<motion.span
							layoutId="mode"
							transition={{ type: "spring", duration: 0.32, bounce: 0.12 }}
						/>
					)}
					<Icon size={16} />
					{name}
				</button>
			))}
		</nav>
	);
}
