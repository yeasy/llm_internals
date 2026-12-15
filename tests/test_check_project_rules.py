import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "check_project_rules.py"


def load_checker():
    spec = importlib.util.spec_from_file_location("check_project_rules", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class CheckProjectRulesTest(unittest.TestCase):
    def test_explicit_html_anchors_are_valid_but_code_and_comments_are_not(self):
        checker = load_checker()
        anchors = checker.heading_anchors(
            '## Topic\n\n<a id="stable-topic"></a>\n'
            "<a name='legacy-topic'></a>\n"
            '<!-- <a id="comment-only"></a> -->\n'
            '```html\n<a id="example-only"></a>\n```\n'
            '`<a id="inline-example"></a>`\n'
            '``code with ` and <a name="double-backtick-example"></a>``\n'
        )
        self.assertEqual(anchors, {"topic", "stable-topic", "legacy-topic"})

    def test_heading_checks_catch_skipped_levels_and_wrong_first_heading(self):
        checker = load_checker()
        path = ROOT / "01_intro" / "1.1_bad.md"
        text = "# Wrong first heading\n\n### Skipped child\n"

        issues = checker.check_headings(path, text)

        self.assertIn(
            "01_intro/1.1_bad.md:1: section files must start with level-2 heading",
            issues,
        )
        self.assertIn(
            "01_intro/1.1_bad.md:3: heading level jumps from H1 to H3",
            issues,
        )

    def test_local_links_validate_anchors_and_reject_escaped_paths(self):
        checker = load_checker()
        with tempfile.TemporaryDirectory(dir=ROOT) as temp_dir:
            temp_path = Path(temp_dir)
            target = temp_path / "target.md"
            target.write_text("## Good Heading\n", encoding="utf-8")
            source = temp_path / "source.md"
            text = (
                "[good](target.md#good-heading)\n"
                "[bad anchor](target.md#missing-heading)\n"
                "[escaped](../../outside.md)\n"
            )

            issues = checker.check_links(source, text)

            self.assertIn(
                f"{source.relative_to(ROOT)}:2: missing local link anchor: "
                "target.md#missing-heading",
                issues,
            )
            self.assertIn(
                f"{source.relative_to(ROOT)}:3: local link escapes book root: ../../outside.md",
                issues,
            )
            self.assertTrue(all("good-heading" not in issue for issue in issues))

    def test_english_contents_cover_the_same_chapters_and_use_local_paths(self):
        checker = load_checker()
        english = ROOT / "en"
        contents = (english / "SUMMARY.md").read_text(encoding="utf-8")
        original = (ROOT / "SUMMARY.md").read_text(encoding="utf-8")
        self.assertEqual(
            checker.summary_markdown_targets(original),
            checker.summary_markdown_targets(contents),
        )
        self.assertEqual(checker.check_headings(english / "SUMMARY.md", contents), [])
        files = [english / "SUMMARY.md", english / "README.md", english / "extra.md"]
        issues = checker.check_summary_coverage(
            "* [Home](README.md)\n* [Missing](missing.md)\n", files, base=english
        )
        self.assertEqual(issues, [
            "en/SUMMARY.md: missing Markdown file from summary: extra.md",
            "en/SUMMARY.md: missing local link target: missing.md",
        ])

    def test_summary_coverage_flags_unlisted_markdown(self):
        checker = load_checker()
        files = [
            ROOT / "README.md",
            ROOT / "SUMMARY.md",
            ROOT / "chapter.md",
            ROOT / "unlisted.md",
        ]
        summary_text = "* [Home](README.md)\n* [Chapter](chapter.md)\n"

        issues = checker.check_summary_coverage(summary_text, files)

        self.assertIn("SUMMARY.md: missing Markdown file from summary: unlisted.md", issues)

    def test_summary_coverage_exempts_tooling_docs_but_not_chapters(self):
        """`tools/` 与 `tests/` 下的说明文档不必进目录；章节文件必须进。"""
        checker = load_checker()
        files = [
            ROOT / "README.md",
            ROOT / "tools" / "figures" / "README.md",
            ROOT / "tests" / "notes.md",
            ROOT / "06_training_techniques" / "6.9_new.md",
        ]
        summary_text = "* [Home](README.md)\n"

        issues = checker.check_summary_coverage(summary_text, files)

        self.assertEqual(
            issues,
            [
                "SUMMARY.md: missing Markdown file from summary: "
                "06_training_techniques/6.9_new.md"
            ],
        )


if __name__ == "__main__":
    unittest.main()
