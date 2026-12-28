import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import { Toaster } from "@/components/ui/sonner";
import { App } from "./App";

const rootElement = document.getElementById("root");

if (!rootElement || rootElement === null) {
	throw new Error("Failed to mount root element");
}

createRoot(rootElement).render(
	<StrictMode>
		<Toaster />
		<App />
	</StrictMode>,
);
