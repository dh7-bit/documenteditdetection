import pytesseract
def get_ocr(gray):
    data = pytesseract.image_to_data(
    gray,
    output_type=pytesseract.Output.DICT,
    config='--oem 3 --psm 6'
)
    return data
