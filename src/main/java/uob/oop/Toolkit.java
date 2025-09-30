package uob.oop;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.net.URISyntaxException;
import java.net.URL;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.stream.Stream;

public class Toolkit {
    public static List<String> listVocabulary = null;
    public static List<double[]> listVectors = null;
    private static final String FILENAME_GLOVE = "glove.6B.50d_Reduced.csv";

    public static final String[] STOPWORDS = {"a", "able", "about", "across", "after", "all", "almost", "also", "am", "among", "an", "and", "any", "are", "as", "at", "be", "because", "been", "but", "by", "can", "cannot", "could", "dear", "did", "do", "does", "either", "else", "ever", "every", "for", "from", "get", "got", "had", "has", "have", "he", "her", "hers", "him", "his", "how", "however", "i", "if", "in", "into", "is", "it", "its", "just", "least", "let", "like", "likely", "may", "me", "might", "most", "must", "my", "neither", "no", "nor", "not", "of", "off", "often", "on", "only", "or", "other", "our", "own", "rather", "said", "say", "says", "she", "should", "since", "so", "some", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "tis", "to", "too", "twas", "us", "wants", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "yet", "you", "your"};

    public void loadGlove() throws IOException {
        BufferedReader myReader = null;
        //TODO Task 4.1 - 5 marks
        if(listVocabulary == null || listVocabulary.size() != 38534) {
            listVocabulary = new ArrayList<>();
            listVectors = new ArrayList<>();
            try {
                File gloveFile = Toolkit.getFileFromResource(FILENAME_GLOVE);
                try {
                    myReader = new BufferedReader(new FileReader(gloveFile.getPath()));
                    for (int i = 0; i < 38534; i++) {
                        String[] line = myReader.readLine().split(",");
                        listVocabulary.add(line[0]);
                        double[] vectors = new double[line.length - 1];
                        for (int j = line.length - 1; j > 0; j--)
                            vectors[j - 1] = Double.parseDouble(line[j]);
                        listVectors.add(vectors);
                    }
                } catch (IOException error) {
                    System.out.println(error.getMessage());
                    throw new RuntimeException(error.getMessage());
                }
            } catch (URISyntaxException error) {
                throw new RuntimeException(error);
            }
        }
    }

    private static File getFileFromResource(String fileName) throws URISyntaxException {
        ClassLoader classLoader = Toolkit.class.getClassLoader();
        URL resource = classLoader.getResource(fileName);
        if (resource == null) {
            throw new IllegalArgumentException(fileName);
        } else {
            return new File(resource.toURI());
        }
    }

    public List<NewsArticles> loadNews() {
        List<NewsArticles> listNews = new ArrayList<>();
        //TODO Task 4.2 - 5 Marks
        if (AdvancedNewsClassifier.listNews != null) {
            listNews = AdvancedNewsClassifier.listNews;
            return listNews;
        }
        String folderPath = "src/main/resources/News";
        File newsFolder = new File(folderPath);
        File[] newsFiles = newsFolder.listFiles();
        if (newsFiles != null)
            for (int i = 1; i < newsFiles.length + 1; i++) {
                String fileName = String.format("%s/%02d.htm", folderPath, i);
                File newsFile = new File(fileName);
                if (!newsFile.exists()) continue;
                try {
                    String _html = Files.readString(Paths.get(newsFile.getPath()));
                    NewsArticles article = new NewsArticles(HtmlParser.getNewsTitle(_html), HtmlParser.getNewsContent(_html), HtmlParser.getDataType(_html), HtmlParser.getLabel(_html));
                    listNews.add(article);
                } catch (IOException error) {
                    throw new RuntimeException(error);
                }
            }
        AdvancedNewsClassifier.listNews = listNews;
        return listNews;
        }

    public static List<String> getListVocabulary() {
        return listVocabulary;
    }

    public static List<double[]> getlistVectors() {
        return listVectors;
    }
}
