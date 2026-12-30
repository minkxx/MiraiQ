import { ArrowRight, AtSign, LockKeyhole } from "lucide-react";
import { motion } from "motion/react";
import { Brand } from "@/components/Header";
import { RecentProfiles } from "@/components/Profile";
import { go } from "@/lib/navigation";

export function Welcome() {
	return (
		<main className="welcome">
			<img className="scene" alt="" src="/scenery.svg" />
			<div className="welcome-inner">
				<Brand />
				<motion.section
					initial={{ opacity: 0, y: 14 }}
					animate={{ opacity: 1, y: 0 }}
					transition={{ duration: 0.55 }}
				>
					<h1>
						Your taste.
						<br />
						Your next <em>anime.</em>
					</h1>
					<p>
						Find your next favorite anime with recommendations shaped by your
						AniList ratings.
					</p>
					<form
						onSubmit={(e) => {
							e.preventDefault();
							const name = String(
								new FormData(e.currentTarget).get("username"),
							).trim();
							if (name) go(name);
						}}
					>
						<label>
							<AtSign size={19} />
							<input
								aria-label="AniList username"
								required
								pattern=".*\S.*"
								name="username"
								autoComplete="off"
								placeholder="AniList username"
							/>
						</label>
						<motion.button
							type="submit"
							className="primary"
							whileTap={{ scale: 0.97 }}
						>
							Discover <ArrowRight size={18} />
						</motion.button>
					</form>
					<RecentProfiles onPick={(name) => go(name)} />
					<small>
						<LockKeyhole size={14} />
						Uses your public list. No password needed.
					</small>
				</motion.section>
			</div>
		</main>
	);
}
