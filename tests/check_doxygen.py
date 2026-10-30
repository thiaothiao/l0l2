"""Validate emitted Doxygen XML, including named parameters and return values.

Some Doxygen 1.10 builds report WARN_NO_PARAMDOC even for a minimal documented
function. Checking the emitted XML avoids those false positives while enforcing
that readers actually receive nonempty method, parameter, and return contracts.
"""
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


def content(element):
    """Return normalized rendered text, or an empty string for a missing node."""
    return ''.join(element.itertext()).strip() if element is not None else ''


def check(xml_dir, source_root=None):
    """Return coverage violations for unique, project-owned method declarations."""
    violations = []
    seen = set()
    checked = 0
    emitted_sources = set()
    directory = Path(xml_dir)
    index = directory / 'index.xml'
    if index.is_file():
        # Doxygen may leave XML files from removed compounds in an existing
        # output directory. Only the current index defines the generated API.
        xml_files = [directory / (entry.get('refid') + '.xml')
                     for entry in ET.parse(index).getroot().findall('compound')]
    else:
        xml_files = sorted(directory.glob('*.xml'))
    for xml_file in xml_files:
        document = ET.parse(xml_file).getroot()
        for compound in document.findall('compounddef'):
            if compound.get('kind') == 'file':
                location = compound.find('location')
                if location is not None:
                    emitted_sources.add(location.get('file', '').replace('\\', '/'))
        for member in document.iter('memberdef'):
            if member.get('kind') != 'function':
                continue
            location = member.find('location')
            if location is None:
                continue
            source = location.get('file', '').replace('\\', '/')
            # Public headers, registration helpers, and the documented example API.
            if not (source.startswith(('l0l2/', 'python/')) or '/l0l2/' in source
                    or source.endswith('examples/simu.hpp')):
                continue
            key = (source, location.get('line'), member.findtext('name'))
            if key in seen:
                continue
            seen.add(key)
            checked += 1
            name = member.findtext('qualifiedname') or member.findtext('name')
            prefix = f'{source}:{location.get("line")}: {name}'
            if not content(member.find('briefdescription')):
                violations.append(prefix + ': missing method brief')
            documented = {}
            for parameter_list in member.iter('parameterlist'):
                if parameter_list.get('kind') != 'param':
                    continue
                for item in parameter_list.findall('parameteritem'):
                    for parameter_name in item.findall('parameternamelist/parametername'):
                        documented[content(parameter_name)] = content(item.find('parameterdescription'))
            for parameter in member.findall('param'):
                parameter_name = parameter.findtext('declname')
                if parameter_name and not documented.get(parameter_name):
                    violations.append(prefix + ': missing parameter ' + parameter_name)
            result_type = content(member.find('type'))
            result_type = re.sub(r'\b(?:constexpr|consteval|inline|static|virtual|explicit)\b', '', result_type).strip()
            if result_type and result_type != 'void' and member.findtext('name') != 'PYBIND11_MODULE':
                returns = [content(section) for section in member.iter('simplesect')
                           if section.get('kind') == 'return']
                if not any(returns):
                    violations.append(prefix + ': missing return description')
    if not checked:
        violations.append('No documented project methods found; check the XML directory and Doxygen inputs.')
    if source_root is not None:
        root = Path(source_root).resolve()
        # The supplied archival adapter includes the absent CCD l0l2.hpp;
        # it is not part of the supported SPCA relaxation API.
        exclusions = {'l0l2/pca/solver.hpp'}
        expected = {path.relative_to(root).as_posix()
                    for folder in ('l0l2', 'python')
                    for path in (root / folder).rglob('*')
                    if path.suffix in ('.hpp', '.cpp')} - exclusions
        normalized = set()
        for source in emitted_sources:
            path = Path(source)
            if path.is_absolute():
                try:
                    source = path.resolve().relative_to(root).as_posix()
                except ValueError:
                    continue
            normalized.add(source)
        for source in sorted(expected - normalized):
            violations.append(source + ': source file missing from current Doxygen index')
        if not expected:
            violations.append('No project source inventory found; check the source root.')
    return checked, violations


if __name__ == '__main__':
    count, errors = check(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        raise SystemExit(1)
    print(f'Doxygen coverage passed for {count} unique project methods.')
