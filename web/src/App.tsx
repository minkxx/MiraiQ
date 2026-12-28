"use client";
import * as React from "react";
import { Navbar, type View } from "@/components/layout/Navbar";
import { Dashboard } from "@/pages/Dashboard";
import { Home } from "@/pages/Home";
import { Recommendations } from "@/pages/Recommendations";
import { Train } from "@/pages/Train";

export function App() {
	const [view, setView] = React.useState<View>("home");
	const [username, setUsername] = React.useState("minkxx");

	return (
		<div className="min-h-screen flex flex-col bg-background text-foreground">
			<Navbar view={view} setView={setView} username={username} />
			<main className="flex-1 max-w-6xl mx-auto px-4 py-8">
				{view === "home" && (
					<Home setView={setView} setUsername={setUsername} />
				)}
				{view === "dashboard" && (
					<Dashboard username={username} setView={setView} />
				)}
				{view === "recommendations" && (
					<Recommendations username={username} setView={setView} />
				)}
				{view === "train" && <Train username={username} setView={setView} />}
			</main>
		</div>
	);
}
