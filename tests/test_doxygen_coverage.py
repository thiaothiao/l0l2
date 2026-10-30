"""Negative controls for the generated-Doxygen documentation coverage check."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
from check_doxygen import check


class DocumentationCoverageTests(unittest.TestCase):
    """Verify that incomplete rendered contracts cannot silently pass."""

    def inspect(self, brief=True, parameter=True, returns=True, result='int', name='sample'):
        """Check one generated method with independently removable contract sections."""
        brief_xml = '<briefdescription><para>Example contract.</para></briefdescription>' if brief else ''
        parameter_xml = '''<parameterlist kind="param"><parameteritem>
            <parameternamelist><parametername>value</parametername></parameternamelist>
            <parameterdescription><para>Input integer.</para></parameterdescription>
            </parameteritem></parameterlist>''' if parameter else ''
        return_xml = '<simplesect kind="return"><para>Result integer.</para></simplesect>' if returns else ''
        xml = f'''<doxygen><compounddef><sectiondef><memberdef kind="function">
            <name>{name}</name><type>{result}</type>
            <location file="l0l2/example.hpp" line="1"/>
            <param><type>int</type><declname>value</declname></param>
            {brief_xml}<detaileddescription>{parameter_xml}{return_xml}</detaileddescription>
            </memberdef></sectiondef></compounddef></doxygen>'''
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'example.xml').write_text(xml)
            return check(directory)

    def test_complete_contract(self):
        """A complete method is counted exactly once and accepted."""
        self.assertEqual(self.inspect(), (1, []))

    def test_missing_contract_sections(self):
        """Removing the brief, named parameter, or return contract causes failure."""
        for missing in ('brief', 'parameter', 'returns'):
            with self.subTest(missing=missing):
                count, errors = self.inspect(**{missing: False})
                self.assertEqual(count, 1)
                self.assertTrue(errors)

    def test_constexpr_void_and_constructor(self):
        """Void methods and constexpr constructors do not require return sections."""
        self.assertEqual(self.inspect(returns=False, result='constexpr void'), (1, []))
        self.assertEqual(self.inspect(returns=False, result='constexpr', name='Param'), (1, []))

    def test_empty_directory_fails(self):
        """A missing XML generation step cannot be mistaken for full coverage."""
        with tempfile.TemporaryDirectory() as directory:
            count, errors = check(directory)
        self.assertEqual(count, 0)
        self.assertTrue(errors)

    def test_stale_xml_is_not_coverage(self):
        """Old XML files cannot make an empty current API appear documented."""
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'index.xml').write_text('<doxygenindex/>')
            Path(directory, 'obsolete.xml').write_text('not current XML')
            count, errors = check(directory)
        self.assertEqual(count, 0)
        self.assertTrue(errors)

    def test_source_omitted_from_inputs_fails(self):
        """Even an un-emitted new header must fail the source-inventory check."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'l0l2').mkdir()
            header = root / 'l0l2/new_solver.hpp'
            header.write_text('/// New solver header.')
            xml = root / 'xml'
            xml.mkdir()
            (xml / 'index.xml').write_text('<doxygenindex/>')
            _, errors = check(xml, root)
            self.assertTrue(any('l0l2/new_solver.hpp: source file missing' in error for error in errors))
            (xml / 'index.xml').write_text('<doxygenindex><compound kind="file" refid="new"/></doxygenindex>')
            (xml / 'new.xml').write_text('<doxygen><compounddef kind="file"><location file="l0l2/new_solver.hpp"/></compounddef></doxygen>')
            _, errors = check(xml, root)
            self.assertFalse(any('source file missing' in error for error in errors))

    def test_stale_unindexed_header_does_not_satisfy_inventory(self):
        """A removed input cannot be hidden by a leftover file compound."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'l0l2').mkdir()
            (root / 'l0l2/solver.hpp').write_text('/// Solver.')
            xml = root / 'xml'
            xml.mkdir()
            (xml / 'index.xml').write_text('<doxygenindex/>')
            (xml / 'stale.xml').write_text('<doxygen><compounddef kind="file"><location file="l0l2/solver.hpp"/></compounddef></doxygen>')
            _, errors = check(xml, root)
            self.assertTrue(any('l0l2/solver.hpp: source file missing' in error for error in errors))


if __name__ == '__main__':
    unittest.main()
