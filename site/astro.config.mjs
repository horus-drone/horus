import { defineConfig } from "astro/config";
import starlight from "@astrojs/starlight";

export default defineConfig({
  site: "https://horus-drone.github.io",
  base: "/horus",
  integrations: [
    starlight({
      title: "HORUS",
      description: "Safety-first, latency-tolerant autonomous drone supervision with ArduPilot and HORUS Studio.",
      logo: {
        src: "./src/assets/logo.svg",
      },
      favicon: "/favicon.svg",
      social: {
        github: "https://github.com/horus-drone/horus",
      },
      editLink: {
        baseUrl: "https://github.com/horus-drone/horus/edit/main/site/",
      },
      customCss: ["./src/styles/custom.css"],
      sidebar: [
        {
          label: "Getting Started",
          items: [
            { label: "Installation", slug: "getting-started/installation" },
            { label: "Quickstart", slug: "getting-started/quickstart" },
            { label: "AI Providers & Crew", slug: "getting-started/ai-providers" },
          ],
        },
        {
          label: "Core Concepts & Safety",
          items: [
            { label: "Architecture", slug: "concepts/architecture" },
            { label: "Safety Model", slug: "concepts/safety-model" },
            { label: "Vision & Latency", slug: "concepts/vision-and-latency" },
            { label: "Crew", slug: "concepts/crew" },
          ],
        },
        {
          label: "Simulation Worlds",
          items: [
            { label: "Built-in 3D World", slug: "simulation/builtin-3d" },
            { label: "Gazebo Harmonic", slug: "simulation/gazebo" },
            { label: "GTA V Integration", slug: "simulation/gta-v" },
          ],
        },
        {
          label: "Real Hardware & Field Ops",
          items: [
            { label: "Companion Setup", slug: "hardware/companion-setup" },
            { label: "Pre-flight & Testing", slug: "hardware/preflight-and-testing" },
            { label: "Phone Companion App", slug: "hardware/phone-app" },
          ],
        },
        {
          label: "Reference",
          items: [
            { label: "MCP Drone Board Tools", slug: "reference/mcp-tools" },
            { label: "CLI & Configuration", slug: "reference/cli-and-config" },
            { label: "Experiments & Logs", slug: "reference/experiments" },
            { label: "HORUS-Bench", slug: "reference/horus-bench" },
            { label: "Credits & Licenses", slug: "reference/credits-and-licenses" },
          ],
        },
      ],
    }),
  ],
});
