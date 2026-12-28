"use client";
import { Film, Monitor, Moon, Sun } from "lucide-react";
import * as React from "react";
import { Button } from "@/components/ui/button";

export type View = "home" | "dashboard" | "recommendations" | "train";

type NavbarProps = {
	view: View;
	setView: (v: View) => void;
	username: string;
};

export function Navbar({ view, setView, username }: NavbarProps) {
	const [theme, setTheme] = React.useState<"light" | "dark" | "system">(
		"system",
	);

	React.useEffect(() => {
		const root = document.documentElement;
		root.classList.remove("light", "dark");
		if (theme === "system") {
			root.classList.add(
				window.matchMedia("(prefers-color-scheme: dark)").matches
					? "dark"
					: "light",
			);
		} else {
			root.classList.add(theme);
		}
	}, [theme]);

	const cycleTheme = () => {
		setTheme((prev) =>
			prev === "light" ? "dark" : prev === "dark" ? "system" : "light",
		);
	};

	const navItems: { id: View; label: string }[] = [
		{ id: "home", label: "Home" },
		{ id: "dashboard", label: "Dashboard" },
		{ id: "recommendations", label: "Recommendations" },
		{ id: "train", label: "Train Model" },
	];

	return (
		<header className="sticky top-0 z-40 border-b border-border/60 bg-background/80 backdrop-blur-sm supports-backdrop-filter:bg-background/60">
			<div className="px-4 py-3 flex flex-col md:flex-row md:items-center md:justify-between gap-3">
				<div className="flex items-center gap-2.5">
					<Film className="size-6 text-primary" />
					<span className="font-heading font-semibold tracking-tight text-foreground">
						MiraiQ
					</span>
				</div>
				<div className="flex items-center gap-2 w-full md:w-auto justify-center md:justify-end">
					{navItems.map((item) => (
						<Button
							key={item.id}
							onClick={() => setView(item.id)}
							variant={view === item.id ? "default" : "outline"}
							className="px-3"
						>
							{item.label}
						</Button>
					))}
					<Button
						variant="outline"
						size="icon"
						onClick={cycleTheme}
						aria-label="Change theme"
					>
						{theme === "light" ? (
							<Moon className="size-4" />
						) : theme === "dark" ? (
							<Sun className="size-4" />
						) : (
							<Monitor className="size-4" />
						)}
						<span className="sr-only">Change theme</span>
					</Button>
					{username && (
						<Button
							variant="outline"
							className="flex items-center gap-2 px-3 py-2 text-sm"
						>
							<span className="truncate max-w-[120px]">{username}</span>
						</Button>
					)}
				</div>
			</div>
		</header>
	);
}
