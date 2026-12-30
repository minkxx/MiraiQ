import DOMPurify from "dompurify";
import { marked } from "marked";
import { useLayoutEffect, useRef, useState } from "react";

function renderSynopsis(source: string) {
	const markdown = source
		.replace(/(<br\s*\/?>)\s*\n/gi, "$1")
		.replace(
			/~!([\s\S]+?)!~/g,
			"<details><summary>Spoiler</summary>$1</details>",
		);
	const html = marked.parse(markdown, {
		async: false,
		gfm: true,
		breaks: true,
	});
	const fragment = DOMPurify.sanitize(html, {
		RETURN_DOM_FRAGMENT: true,
		ALLOWED_TAGS:
			"p br hr b i em strong u del s small sup sub mark a blockquote ol ul li code pre h1 h2 h3 h4 h5 h6 table thead tbody tr td th details summary ruby rt".split(
				" ",
			),
		ALLOWED_ATTR: ["href", "title", "start"],
		ALLOW_DATA_ATTR: false,
		ALLOW_ARIA_ATTR: false,
	});
	if (!fragment) return document.createTextNode(source);
	for (const link of fragment.querySelectorAll("a")) {
		const href = link.getAttribute("href");
		if (!href || !/^https?:\/\//i.test(href)) {
			link.replaceWith(...link.childNodes);
			continue;
		}
		link.target = "_blank";
		link.rel = "noopener noreferrer";
	}
	return fragment;
}

export function Synopsis({ source }: { source: string }) {
	const ref = useRef<HTMLDivElement>(null);
	const [expanded, setExpanded] = useState(false);
	const [long, setLong] = useState(false);
	useLayoutEffect(() => {
		const el = ref.current;
		if (!el) return;
		el.replaceChildren(renderSynopsis(source));
		const measure = () => setLong(el.scrollHeight > 172);
		measure();
		const observer = new ResizeObserver(measure);
		observer.observe(el);
		return () => observer.disconnect();
	}, [source]);
	return (
		<section className="summary-text">
			<h3>Synopsis</h3>
			<div
				ref={ref}
				className="prose"
				id="synopsis"
				data-short={long && !expanded}
			/>
			{long && (
				<button
					type="button"
					aria-controls="synopsis"
					aria-expanded={expanded}
					onClick={() => setExpanded(!expanded)}
				>
					{expanded ? "Show less" : "Read full synopsis"}
				</button>
			)}
		</section>
	);
}
