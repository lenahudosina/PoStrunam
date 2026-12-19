import io
import unittest
import zipfile

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from server import notation_text


class NotationImport(unittest.TestCase):
    def test_pdf_keeps_tab_lines(self):
        lines = ['e|--0--|', 'B|--1--|', 'G|--0--|', 'D|--2--|', 'A|--3--|', 'E|-----|']
        pdf = PdfWriter()
        page = pdf.add_blank_page(width=400, height=220)
        font = DictionaryObject({
            NameObject('/Type'): NameObject('/Font'),
            NameObject('/Subtype'): NameObject('/Type1'),
            NameObject('/BaseFont'): NameObject('/Courier'),
        })
        page[NameObject('/Resources')] = DictionaryObject({
            NameObject('/Font'): DictionaryObject({NameObject('/F1'): font}),
        })
        stream = DecodedStreamObject()
        commands = ' T* '.join(f'({line}) Tj' for line in lines)
        stream.set_data(f'BT /F1 14 Tf 18 TL 45 175 Td {commands} ET'.encode())
        page[NameObject('/Contents')] = stream
        output = io.BytesIO()
        pdf.write(output)
        self.assertEqual(notation_text(output.getvalue(), 'pdf').splitlines(), lines)

    def test_pdf_without_text_reports_conversion_path(self):
        pdf = PdfWriter()
        pdf.add_blank_page(width=400, height=220)
        output = io.BytesIO()
        pdf.write(output)
        with self.assertRaisesRegex(ValueError, 'MusicXML'):
            notation_text(output.getvalue(), 'pdf')

    def test_mxl_reads_declared_score(self):
        xml = '<score-partwise/>'
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w') as archive:
            archive.writestr('META-INF/container.xml',
                '<container><rootfiles><rootfile full-path="music/score.xml"/></rootfiles></container>')
            archive.writestr('music/score.xml', xml)
        self.assertEqual(notation_text(output.getvalue(), 'mxl'), xml)


if __name__ == '__main__':
    unittest.main()
